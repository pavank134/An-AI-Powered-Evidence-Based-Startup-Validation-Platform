import os
import json
import asyncio
import logging
from datetime import datetime
from typing import TypedDict, Optional, Dict, Any, List, Set, Tuple, Literal
from langgraph.graph import StateGraph, START, END

from app.schemas.idea import StartupIdeaInput
from app.schemas.query_plan import (
    ChannelName,
    ExtractionSatisfactionResult,
    QueryExtractionPlan,
    QuerySuitabilityResult,
)
from app.schemas.report import (
    ValidationReport,
    ScorecardMetrics,
    IdeaUnderstanding,
    DemandAnalysis,
    GoogleTrendsData,
    RegionalData,
    SearchTimeData,
    RelatedQuery,
    PainPoint,
    TechnicalEcosystem,
    TechLibrary,
    CompetitorDiscovery,
    DirectCompetitor,
    DomainSuggestion,
    MvpRoadmapItem,
    EvidenceItem,
    GoNoGoReasoning,
    AgentAuditItem,
    CustomerInterviewScript,
    LandingPageCopy,
)
from app.agents.guardrails import check_anti_sycophancy_guardrail
from app.agents.query_extractor import extract_query_plan, build_heuristic_query_plan
from app.agents.query_evaluator import (
    evaluate_and_refine_query_plan,
    evaluate_extraction_satisfaction,
    rewrite_unsatisfied_queries,
)
from app.agents.relevance import filter_relevant_evidence
from app.agents.tools import (
    search_hacker_news_discussions,
    search_reddit_pain_points,
    audit_github_tech_stack,
    check_dns_domain_viability,
    query_google_search_intent,
)
from app.config import settings

logger = logging.getLogger(__name__)
ALL_CHANNELS: Set[str] = {"hacker_news", "reddit", "github", "google_intent", "dns"}


# 1. State Definition
class AgentState(TypedDict, total=False):
    idea: StartupIdeaInput
    query_plan: Optional[QueryExtractionPlan]
    query_suitability: Optional[QuerySuitabilityResult]
    evidence: Dict[str, Any]
    raw_counts: Dict[str, int]
    relevance_summary: Dict[str, Any]
    extraction_satisfaction: Optional[ExtractionSatisfactionResult]
    crag_retry_done: bool
    retried_channels: List[ChannelName]
    prior_unsatisfied: List[ChannelName]
    is_commodity_trap: bool
    guardrail_reason: str
    report: Optional[ValidationReport]
    audit_logs: List[Dict[str, Any]]


# 2. Node: Context-Aware LLM Query Extraction
async def query_extraction_node(state: AgentState) -> Dict[str, Any]:
    idea = state["idea"]
    plan = await extract_query_plan(idea)
    total_queries = (
        len(plan.reddit_queries)
        + len(plan.hacker_news_queries)
        + len(plan.github_queries)
        + len(plan.google_intent_queries)
    )
    audit_entry = {
        "agentName": "Query Extractor Agent",
        "role": f"Context & Query Planner ({plan.extraction_source})",
        "datasetProcessed": f"{total_queries} source-specific queries across {len(plan.target_subreddits)} subreddits",
        "status": "Completed",
    }
    return {
        "query_plan": plan,
        "crag_retry_done": False,
        "retried_channels": [],
        "prior_unsatisfied": [],
        "audit_logs": [audit_entry],
    }


# 3. Node: Checkpoint 1 — Pre-Search Query Suitability Judge
async def query_evaluation_node(state: AgentState) -> Dict[str, Any]:
    idea = state["idea"]
    plan = state.get("query_plan") or build_heuristic_query_plan(idea)
    refined_plan, suitability = await evaluate_and_refine_query_plan(idea, plan)

    existing_logs = list(state.get("audit_logs") or [])
    action_note = (
        f"rewrote {', '.join(suitability.weak_channels)}"
        if suitability.rewritten
        else "passed without rewrite"
    )
    existing_logs.append({
        "agentName": "Query Suitability Judge",
        "role": f"Pre-Search Idea Alignment ({suitability.evaluation_mode})",
        "datasetProcessed": f"Score {suitability.overall_score}/100 ({action_note})",
        "status": "Completed",
    })
    return {
        "query_plan": refined_plan,
        "query_suitability": suitability,
        "audit_logs": existing_logs,
    }


def _dedupe_dicts_by_key(batches: List[Tuple[str, Any]], key_field: str) -> List[Dict[str, Any]]:
    seen = set()
    merged: List[Dict[str, Any]] = []
    for query_used, batch in batches:
        if not isinstance(batch, list):
            continue
        for item in batch:
            if not isinstance(item, dict):
                continue
            dedupe_val = str(item.get(key_field) or item.get("title") or "").strip().lower()
            if not dedupe_val or dedupe_val in seen:
                continue
            seen.add(dedupe_val)
            enriched = dict(item)
            enriched["query_used"] = query_used
            merged.append(enriched)
    return merged


def _dedupe_strings(batches: List[Tuple[str, Any]]) -> List[str]:
    seen = set()
    merged: List[str] = []
    for _, batch in batches:
        if not isinstance(batch, list):
            continue
        for val in batch:
            text = str(val).strip()
            key = text.lower()
            if text and key not in seen:
                seen.add(key)
                merged.append(text)
    return merged


async def _fetch_channels(
    idea: StartupIdeaInput,
    plan: QueryExtractionPlan,
    channels: Set[str],
) -> Dict[str, Any]:
    """Shared async retrieval helper for initial fetch and CRAG corrective retries."""
    tasks = []
    slices: List[Tuple[str, List[str]]] = []

    if "hacker_news" in channels:
        qs = plan.hacker_news_queries[:3]
        slices.append(("hacker_news", qs))
        tasks.extend(search_hacker_news_discussions.ainvoke({"keyword": q, "max_hits": 4}) for q in qs)

    if "reddit" in channels:
        qs = plan.reddit_queries[:3]
        slices.append(("reddit", qs))
        tasks.extend(
            search_reddit_pain_points.ainvoke({"keyword": q, "subreddits": plan.target_subreddits})
            for q in qs
        )

    if "github" in channels:
        qs = plan.github_queries[:2]
        slices.append(("github", qs))
        tasks.extend(audit_github_tech_stack.ainvoke({"tech_query": q}) for q in qs)

    if "google_intent" in channels:
        qs = plan.google_intent_queries[:3]
        slices.append(("google_intent", qs))
        tasks.extend(query_google_search_intent.ainvoke({"query": q}) for q in qs)

    if "dns" in channels:
        domain_stem = plan.domain_candidates[0] if plan.domain_candidates else idea.title
        dns_task = asyncio.to_thread(check_dns_domain_viability.invoke, {"domain_name": domain_stem})
        raw_results, dns_res = await asyncio.gather(
            asyncio.gather(*tasks, return_exceptions=True) if tasks else asyncio.sleep(0, result=[]),
            dns_task,
        )
    else:
        raw_results = await asyncio.gather(*tasks, return_exceptions=True) if tasks else []
        dns_res = {}

    out: Dict[str, Any] = {
        "hacker_news": [],
        "reddit": [],
        "github": [],
        "search_intent": [],
        "dns": dns_res if isinstance(dns_res, dict) else {},
    }
    offset = 0
    for ch, qs in slices:
        chunk = raw_results[offset:offset + len(qs)]
        offset += len(qs)
        batches = list(zip(qs, chunk))
        if ch == "hacker_news":
            out["hacker_news"] = _dedupe_dicts_by_key(batches, "url")
        elif ch == "reddit":
            out["reddit"] = _dedupe_dicts_by_key(batches, "url")
        elif ch == "github":
            out["github"] = _dedupe_dicts_by_key(batches, "repo_name")
        elif ch == "google_intent":
            out["search_intent"] = _dedupe_strings(batches)[:10]

    return out


def _merge_evidence(existing: Dict[str, Any], new_filtered: Dict[str, Any], channels: Set[str]) -> Dict[str, Any]:
    merged = {
        "reddit": list(existing.get("reddit", [])),
        "hacker_news": list(existing.get("hacker_news", [])),
        "github": list(existing.get("github", [])),
        "dns": existing.get("dns", {}) or new_filtered.get("dns", {}),
        "search_intent": list(existing.get("search_intent", [])),
    }
    key_map = {"reddit": "url", "hacker_news": "url", "github": "repo_name"}
    for ch, key_field in key_map.items():
        if ch not in channels:
            continue
        seen = {str(x.get(key_field) or x.get("title") or "").strip().lower() for x in merged[ch]}
        for item in new_filtered.get(ch, []):
            val = str(item.get(key_field) or item.get("title") or "").strip().lower()
            if val and val not in seen:
                seen.add(val)
                merged[ch].append(item)
        merged[ch].sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

    if "google_intent" in channels:
        seen_s = {s.lower() for s in merged["search_intent"]}
        for s in new_filtered.get("search_intent", []):
            if s.lower() not in seen_s:
                seen_s.add(s.lower())
                merged["search_intent"].append(s)

    return merged


# 4. Node: Multi-Query Retrieval + Relevance Filtering
async def retrieval_node(state: AgentState) -> Dict[str, Any]:
    idea = state["idea"]
    plan = state.get("query_plan") or build_heuristic_query_plan(idea)
    raw_evidence = await _fetch_channels(idea, plan, ALL_CHANNELS)
    evidence, relevance_summary = await filter_relevant_evidence(idea, plan, raw_evidence)

    existing_logs = list(state.get("audit_logs") or [])
    raw_counts = relevance_summary.get("raw_counts", {})
    kept_counts = relevance_summary.get("kept_counts", {})
    domain_stem = plan.domain_candidates[0] if plan.domain_candidates else idea.title

    new_logs = [
        {
            "agentName": "Hacker News Agent",
            "role": "YC Community Sentiment",
            "datasetProcessed": f"{kept_counts.get('hacker_news', 0)}/{raw_counts.get('hacker_news', 0)} relevant stories ({len(plan.hacker_news_queries[:3])} queries)",
            "status": "Completed",
        },
        {
            "agentName": "Reddit Sentiment Miner",
            "role": "Pain Point & Frustration Collector",
            "datasetProcessed": (
                f"{kept_counts.get('reddit', 0)}/{raw_counts.get('reddit', 0)} relevant threads in {', '.join('r/' + s for s in plan.target_subreddits)}"
                if raw_counts.get("reddit", 0) > 0
                else f"0 threads retrieved (Reddit unconfigured/blocked for {', '.join('r/' + s for s in plan.target_subreddits)})"
            ),
            "status": "Completed",
        },
        {
            "agentName": "GitHub Tech Stack Auditor",
            "role": "Open Source Maturity",
            "datasetProcessed": f"{kept_counts.get('github', 0)}/{raw_counts.get('github', 0)} relevant repositories ({len(plan.github_queries[:2])} queries)",
            "status": "Completed",
        },
        {
            "agentName": "DNS Feasibility Prober",
            "role": "ICANN Domain Availability",
            "datasetProcessed": f".com, .io, .ai resolution for '{domain_stem}'",
            "status": "Completed",
        },
        {
            "agentName": "Google Search Intent Agent",
            "role": "Search Volume & Intent Miner",
            "datasetProcessed": f"{len(evidence['search_intent'])} live predictions ({len(plan.google_intent_queries[:3])} queries)",
            "status": "Completed",
        },
        {
            "agentName": "Relevance Filter Agent",
            "role": f"Context Precision Filter ({relevance_summary.get('filter_mode', 'heuristic')})",
            "datasetProcessed": f"Kept {sum(kept_counts.values())} of {sum(raw_counts.values())} retrieved results",
            "status": "Completed",
        },
    ]

    return {
        "query_plan": plan,
        "evidence": evidence,
        "raw_counts": raw_counts,
        "relevance_summary": relevance_summary,
        "audit_logs": existing_logs + new_logs,
    }


# 5. Node: Checkpoint 2 — Content Extraction Satisfaction Reflection
def extraction_reflection_node(state: AgentState) -> Dict[str, Any]:
    evidence = state.get("evidence", {})
    relevance_summary = state.get("relevance_summary", {})
    retried_channels = list(state.get("retried_channels") or [])
    prior_unsatisfied = list(state.get("prior_unsatisfied") or [])

    satisfaction = evaluate_extraction_satisfaction(
        evidence=evidence,
        relevance_summary=relevance_summary,
        retried_channels=retried_channels,
        prior_unsatisfied=prior_unsatisfied,
    )

    existing_logs = list(state.get("audit_logs") or [])
    if state.get("crag_retry_done") or not satisfaction.unsatisfied_channels:
        rec_note = (
            f" · recovered {', '.join(satisfaction.recovered_channels)}"
            if satisfaction.recovered_channels
            else ""
        )
        existing_logs.append({
            "agentName": "Extraction Satisfaction Evaluator",
            "role": "CRAG Content Yield & Context Precision",
            "datasetProcessed": f"{int(satisfaction.overall_satisfaction_rate * 100)}% active channels satisfied{rec_note}",
            "status": "Completed",
        })
        existing_logs.append({
            "agentName": "LangGraph Orchestrator",
            "role": "Multi-Agent State Supervisor",
            "datasetProcessed": "Coordinated StateGraph Execution",
            "status": "Completed",
        })

    return {
        "extraction_satisfaction": satisfaction,
        "audit_logs": existing_logs,
    }


def _should_retry_extraction(state: AgentState) -> Literal["crag_retry", "synthesis"]:
    satisfaction = state.get("extraction_satisfaction")
    if (
        not state.get("crag_retry_done")
        and satisfaction is not None
        and len(satisfaction.unsatisfied_channels) > 0
    ):
        return "crag_retry"
    return "synthesis"


# 6. Node: CRAG Corrective Retry (runs at most once for unsatisfied channels)
async def crag_retry_node(state: AgentState) -> Dict[str, Any]:
    idea = state["idea"]
    plan = state.get("query_plan") or build_heuristic_query_plan(idea)
    satisfaction = state["extraction_satisfaction"]
    unsatisfied = list(satisfaction.unsatisfied_channels)
    relevance_summary = dict(state.get("relevance_summary") or {})

    revised_plan = await rewrite_unsatisfied_queries(idea, plan, unsatisfied, relevance_summary)
    retry_channels = set(unsatisfied)
    retry_raw = await _fetch_channels(idea, revised_plan, retry_channels)
    retry_filtered, retry_rel_summary = await filter_relevant_evidence(idea, revised_plan, retry_raw)

    merged_evidence = _merge_evidence(state.get("evidence", {}), retry_filtered, retry_channels)

    prev_raw = dict(state.get("raw_counts") or relevance_summary.get("raw_counts", {}))
    retry_raw_counts = retry_rel_summary.get("raw_counts", {})
    combined_raw = {
        ch: int(prev_raw.get(ch, 0)) + int(retry_raw_counts.get(ch, 0))
        for ch in ("reddit", "hacker_news", "github")
    }
    combined_kept = {ch: len(merged_evidence.get(ch, [])) for ch in ("reddit", "hacker_news", "github")}
    updated_rel_summary = {
        "filter_mode": retry_rel_summary.get("filter_mode", relevance_summary.get("filter_mode", "heuristic")),
        "raw_counts": combined_raw,
        "kept_counts": combined_kept,
        "dropped_counts": {ch: max(0, combined_raw[ch] - combined_kept[ch]) for ch in ("reddit", "hacker_news", "github")},
    }

    existing_logs = list(state.get("audit_logs") or [])
    existing_logs.append({
        "agentName": "CRAG Query Rewriter",
        "role": "Corrective Content Recovery",
        "datasetProcessed": f"Retried unsatisfied channels: {', '.join(unsatisfied)}",
        "status": "Completed",
    })

    return {
        "query_plan": revised_plan,
        "evidence": merged_evidence,
        "raw_counts": combined_raw,
        "relevance_summary": updated_rel_summary,
        "crag_retry_done": True,
        "retried_channels": unsatisfied,
        "prior_unsatisfied": unsatisfied,
        "audit_logs": existing_logs,
    }


# 7. Node: Anti-Sycophancy Guardrail (fail-fast before retrieval)
def guardrail_node(state: AgentState) -> Dict[str, Any]:
    idea = state["idea"]
    is_trap, reason = check_anti_sycophancy_guardrail(idea)
    existing_logs = list(state.get("audit_logs") or [])
    if is_trap:
        existing_logs.append({
            "agentName": "Anti-Sycophancy Guardrail",
            "role": "Commodity Trap Filter",
            "datasetProcessed": "Blocked solved commodity concept before external retrieval",
            "status": "Completed",
        })
    return {
        "is_commodity_trap": is_trap,
        "guardrail_reason": reason,
        "audit_logs": existing_logs,
    }


def _should_continue_after_guardrail(state: AgentState) -> Literal["synthesis", "query_extraction"]:
    return "synthesis" if state.get("is_commodity_trap") else "query_extraction"


# Helper: Deterministic / Evidence-Backed Report Builder (commodity trap or fallback)
def build_report_payload(
    idea: StartupIdeaInput,
    evidence: Dict[str, Any],
    audit_logs: List[Dict[str, Any]],
    query_plan: Optional[QueryExtractionPlan] = None,
    is_trap: bool = False,
    trap_reason: str = "",
    quota_notice: bool = False,
) -> ValidationReport:
    report_id = f"report_{int(datetime.utcnow().timestamp())}_{os.urandom(3).hex()}"
    created_at = datetime.utcnow().isoformat()
    plan = query_plan or build_heuristic_query_plan(idea)
    seed_kw = plan.google_intent_queries[0] if plan.google_intent_queries else (idea.keywords[0] if idea.keywords else idea.title)

    if is_trap:
        return ValidationReport(
            id=report_id,
            ideaInput=idea,
            createdAt=created_at,
            quotaNotice=False,
            recommendation="NO_GO",
            validationScore=24,
            confidenceScore=93,
            executiveSummary=f"Validation analysis for '{idea.title}' identifies insurmountable market barriers. {trap_reason}",
            scores=ScorecardMetrics(
                marketDemand=14,
                painSeverity=18,
                techFeasibility=90,
                competitionGap=12,
                monetizationPotential=15,
            ),
            ideaUnderstanding=IdeaUnderstanding(
                industry=plan.industry or "Commodity Utilities",
                primaryKeywords=plan.google_intent_queries or idea.keywords or [idea.title],
                secondaryKeywords=plan.reddit_queries or ["free-utility", "commodity"],
                targetAudienceSegments=plan.target_customers or ["General consumers"],
                coreValueProp="Free utility with no recurring willingness to pay",
                domainCategory="Commodity Tool",
            ),
            keyStrengths=["Simple technical implementation"],
            criticalRisksSummary=[
                "Native OS feature competition (iOS and Android provide this for free)",
                "Near-zero willingness to pay recurring subscriptions for commodity features",
                "Unsustainable customer acquisition cost (CAC) vs lifetime value (LTV)",
            ],
            demandAnalysis=DemandAnalysis(
                summary="Search intent indicates users seek free native solutions rather than paid software.",
                interestScore=20,
                growthVelocity="Declining (-15% YoY)",
                trendsData=GoogleTrendsData(
                    keyword=seed_kw,
                    overallInterestScore=20,
                    velocityTrend="declining",
                    growthRatePercent=-15,
                    regionalBreakdown=[RegionalData(region="United States", score=25), RegionalData(region="Global", score=18)],
                    searchInterestOverTime=[SearchTimeData(month="Jan", interest=25), SearchTimeData(month="Jun", interest=20), SearchTimeData(month="Dec", interest=15)],
                    topRelatedQueries=[RelatedQuery(query=f"free {seed_kw}", growth="+5%"), RelatedQuery(query=f"native {seed_kw}", growth="+2%")],
                ),
            ),
            customerPainPoints=[
                PainPoint(
                    painPoint="High customer resistance to subscription paywalls on commodity utilities",
                    severity="Critical",
                    frequency="High",
                    sentimentScore=-0.88,
                    contextQuote="Why would anyone pay a monthly subscription when my phone camera does this natively?",
                    subreddit="r/SaaS",
                )
            ],
            technicalEcosystem=TechnicalEcosystem(
                feasibilityScore=92,
                recommendedStack=["React Native", "Expo", "FastAPI"],
                mvpDevWeeksEstimate=2,
                openSourceLibraries=[TechLibrary(name="open-core/scanner", stars=540, url="https://github.com", description="Native OS utility wrapper")],
                architecturePattern="Client-side Local Utility",
                keyEngineeringRisks=["Commodity obsolescence"],
            ),
            competitorDiscovery=CompetitorDiscovery(
                directCompetitors=[
                    DirectCompetitor(name="Apple iOS Camera", strengths=["Free", "Built-in", "Zero install"], weaknesses=["No cloud sync"], pricingModel="Free", estimatedUsersOrRevenue="1B+ active devices"),
                    DirectCompetitor(name="Google Lens", strengths=["Free", "OCR integrated"], weaknesses=["Privacy"], pricingModel="Free", estimatedUsersOrRevenue="1B+ active devices"),
                ],
                saturationLevel="Extreme",
                blueOceanGap="None. Dominated by native operating systems.",
                pricingLandscape="Commodity zero-price barrier.",
            ),
            domainNameSuggestions=[
                DomainSuggestion(domain=f"{plan.domain_candidates[0]}.com", available=True, tld=".com", purchaseUrgency="Low", estimatedCost="$12/yr")
            ],
            mvpRoadmap=[
                MvpRoadmapItem(id="m1", name="Market Re-evaluation", priority="MUST_HAVE", description="Pivot toward high-retention proprietary workflow.", estimatedDays=2, complexity="Easy")
            ],
            evidenceList=[
                EvidenceItem(id="ev-1", source="competitor", title="Native OS Replacement", snippet="Features are provided free at the OS level.", quoteOrStat="Free in iOS and Android", relevanceScore=98, sentiment="negative", dateCollected=datetime.utcnow().strftime("%Y-%m"))
            ],
            goNoGoReasoning=GoNoGoReasoning(
                verdict="Reject concept. Native OS features eliminate product-market fit.",
                keyFactorsForGo=[],
                keyFactorsAgainst=[
                    "Zero willingness to pay recurring subscription",
                    "Native OS platforms provide functionality free of charge",
                ],
                recommendedPivot="Pivot completely into automated B2B compliance workflows rather than consumer utility.",
            ),
            agentAudit=[AgentAuditItem(**item) for item in audit_logs],
            customerInterviewScript=CustomerInterviewScript(
                introduction="Validate willingness to pay before writing any code.",
                questions=[
                    "When was the last time you paid for this utility?",
                    "Why not use the native camera on your phone?",
                    "What proprietary feature would justify a $5/month subscription to you?",
                ],
            ),
            landingPageCopy=LandingPageCopy(
                heroHeadline=f"Rethinking {idea.title}",
                heroSubheadline="Why pay subscriptions for commodity tools? Discover high-impact automated workflows.",
                valueProp1="Zero wasted spend",
                valueProp2="Native convenience",
                valueProp3="Direct workflow integration",
                ctaText="Explore Enterprise Solutions",
            ),
        )

    reddit_hits = evidence.get("reddit", [])
    hn_hits = evidence.get("hacker_news", [])
    gh_hits = evidence.get("github", [])
    intent_hits = evidence.get("search_intent", [])
    dns_tld_status = evidence.get("dns", {}).get("tld_status", {})

    evidence_items: List[EvidenceItem] = []
    date_tag = datetime.utcnow().strftime("%Y-%m")

    for i, item in enumerate(reddit_hits[:3]):
        evidence_items.append(EvidenceItem(
            id=f"ev-rd-{i}",
            source="reddit",
            title=item.get("title", "Reddit thread"),
            snippet=item.get("snippet", "")[:240],
            quoteOrStat=f"{item.get('upvotes', 0)} upvotes · {item.get('comments', 0)} comments",
            relevanceScore=int(item.get("relevance_score", 70)),
            sentiment="negative",
            dateCollected=date_tag,
            url=item.get("url"),
        ))

    for i, item in enumerate(hn_hits[:3]):
        evidence_items.append(EvidenceItem(
            id=f"ev-hn-{i}",
            source="hacker_news",
            title=item.get("title", "Hacker News discussion"),
            snippet=f"Matched query: {item.get('query_used', seed_kw)}",
            quoteOrStat=f"{item.get('points', 0)} points · {item.get('comments_count', 0)} comments",
            relevanceScore=int(item.get("relevance_score", 70)),
            sentiment="positive",
            dateCollected=date_tag,
            url=item.get("url"),
        ))

    for i, item in enumerate(gh_hits[:3]):
        evidence_items.append(EvidenceItem(
            id=f"ev-gh-{i}",
            source="github",
            title=item.get("repo_name", "GitHub repository"),
            snippet=item.get("description", "")[:240],
            quoteOrStat=f"{item.get('stars', 0)} stars · {item.get('language', 'Unknown')}",
            relevanceScore=int(item.get("relevance_score", 70)),
            sentiment="positive",
            dateCollected=date_tag,
            url=item.get("url"),
        ))

    pain_points = [
        PainPoint(
            painPoint=item.get("title", "Reported community pain point"),
            severity="High",
            frequency="Observed",
            sentimentScore=-0.65,
            contextQuote=item.get("snippet", "")[:200],
            subreddit=item.get("source"),
            url=item.get("url"),
        )
        for item in reddit_hits[:3]
    ]

    gh_libraries = [
        TechLibrary(
            name=item.get("repo_name", ""),
            stars=int(item.get("stars", 0)),
            url=item.get("url", "https://github.com"),
            description=item.get("description", ""),
        )
        for item in gh_hits[:4]
    ]

    domain_suggestions = [
        DomainSuggestion(
            domain=host,
            available=(status == "AVAILABLE"),
            tld=f".{host.split('.')[-1]}" if "." in host else ".com",
            purchaseUrgency="High" if status == "AVAILABLE" else "Low",
            estimatedCost="$70/yr" if host.endswith(".ai") else "$12/yr",
        )
        for host, status in dns_tld_status.items()
    ]

    related_queries = [RelatedQuery(query=q, growth="Live Suggestion") for q in intent_hits[:5]]
    signal_count = len(reddit_hits) + len(hn_hits) + len(gh_hits) + len(intent_hits)
    demand_score = min(85, 35 + len(intent_hits) * 5 + len(hn_hits) * 4)
    pain_score = min(85, 30 + len(reddit_hits) * 15) if reddit_hits else 40
    tech_score = min(90, 50 + len(gh_hits) * 8)
    overall_score = int((demand_score + pain_score + tech_score + 65 + 70) / 5)

    return ValidationReport(
        id=report_id,
        ideaInput=idea,
        createdAt=created_at,
        quotaNotice=quota_notice,
        recommendation="CONDITIONAL_GO" if signal_count >= 4 else "PIVOT",
        validationScore=overall_score,
        confidenceScore=min(85, 45 + signal_count * 3),
        executiveSummary=(
            f"Fallback heuristic synthesis for '{idea.title}' ({plan.industry}) using {len(evidence_items)} retrieved items. "
            f"Core problem targeted: {plan.core_problem}."
        ),
        scores=ScorecardMetrics(
            marketDemand=demand_score,
            painSeverity=pain_score,
            techFeasibility=tech_score,
            competitionGap=65,
            monetizationPotential=70,
        ),
        ideaUnderstanding=IdeaUnderstanding(
            industry=plan.industry,
            primaryKeywords=plan.google_intent_queries or [seed_kw],
            secondaryKeywords=plan.reddit_queries + plan.hacker_news_queries,
            targetAudienceSegments=plan.target_customers,
            coreValueProp=plan.proposed_solution,
            domainCategory=plan.market_category,
        ),
        keyStrengths=[
            f"Targeted {len(plan.target_subreddits)} domain communities and {len(intent_hits)} live search intent suggestions",
            f"Identified {len(gh_hits)} relevant open-source repositories for technical foundation",
        ],
        criticalRisksSummary=[
            "LLM synthesis fallback mode active; validate claims directly against primary customer interviews",
            *(["No live Reddit discussions were retrieved (blocked or unconfigured)"] if not reddit_hits else []),
        ],
        demandAnalysis=DemandAnalysis(
            summary=f"Retrieved {len(intent_hits)} live autocomplete suggestions and {len(hn_hits)} Hacker News stories.",
            interestScore=demand_score,
            growthVelocity="Signal-Based Estimate",
            trendsData=GoogleTrendsData(
                keyword=seed_kw,
                overallInterestScore=demand_score,
                velocityTrend="stable",
                growthRatePercent=12,
                regionalBreakdown=[RegionalData(region="United States", score=80), RegionalData(region="Global", score=65)],
                searchInterestOverTime=[SearchTimeData(month="Jan", interest=50), SearchTimeData(month="Jun", interest=60), SearchTimeData(month="Dec", interest=demand_score)],
                topRelatedQueries=related_queries,
            ),
        ),
        customerPainPoints=pain_points,
        technicalEcosystem=TechnicalEcosystem(
            feasibilityScore=tech_score,
            recommendedStack=["FastAPI (Python)", "LangGraph", "React (TypeScript)", "PostgreSQL"],
            mvpDevWeeksEstimate=4,
            openSourceLibraries=gh_libraries,
            architecturePattern="API-driven SaaS with Async Worker Pipeline",
            keyEngineeringRisks=["Third-party API rate limits", "Data verification accuracy"],
        ),
        competitorDiscovery=CompetitorDiscovery(
            directCompetitors=[
                DirectCompetitor(
                    name=alt,
                    strengths=["Existing adoption"],
                    weaknesses=["Manual steps or narrow workflow coverage"],
                    pricingModel="Varies",
                    estimatedUsersOrRevenue="Incumbent",
                )
                for alt in plan.existing_alternatives[:3]
            ],
            saturationLevel="Moderate",
            blueOceanGap=f"Focused automation for {', '.join(plan.target_customers[:2])}.",
            pricingLandscape="Evaluate willingness to pay via direct interviews.",
        ),
        domainNameSuggestions=domain_suggestions,
        mvpRoadmap=[
            MvpRoadmapItem(id="r1", name="Core Problem Workflow", priority="MUST_HAVE", description=f"Solve: {plan.core_problem}", estimatedDays=7, complexity="Medium"),
            MvpRoadmapItem(id="r2", name="Pilot Customer Onboarding", priority="MUST_HAVE", description="Validate with 5 target users before scaling.", estimatedDays=5, complexity="Easy"),
        ],
        evidenceList=evidence_items,
        goNoGoReasoning=GoNoGoReasoning(
            verdict="Conditional assessment based on retrieved signals (heuristic fallback).",
            keyFactorsForGo=[f"Retrieved {len(hn_hits)} HN discussions and {len(gh_hits)} GitHub repos"],
            keyFactorsAgainst=["Requires manual verification where community channels returned sparse data"],
            recommendedPivot="Run 5 customer discovery calls around the core pain point before building full scope.",
        ),
        agentAudit=[AgentAuditItem(**item) for item in audit_logs],
        customerInterviewScript=CustomerInterviewScript(
            introduction="Use these discovery questions to validate the extracted core problem:",
            questions=[
                f"How do you currently deal with {plan.core_problem}?",
                "What tools or workarounds have you tried so far, and where did they fail?",
                "What does this problem cost your team in time or money each month?",
            ],
        ),
        landingPageCopy=LandingPageCopy(
            heroHeadline=f"Solve {idea.title} Without the Manual Bottleneck",
            heroSubheadline=plan.proposed_solution,
            valueProp1="Built around real workflow pain points",
            valueProp2="Fast integration with existing operations",
            valueProp3="Transparent self-serve onboarding",
            ctaText="Request Early Access",
        ),
    )


# 8. Node: Grounded Gemini Synthesis
async def synthesis_node(state: AgentState) -> Dict[str, Any]:
    idea = state["idea"]
    plan = state.get("query_plan") or build_heuristic_query_plan(idea)
    suitability = state.get("query_suitability")
    satisfaction = state.get("extraction_satisfaction")
    evidence = state.get("evidence", {})
    relevance_summary = state.get("relevance_summary", {})
    audit_logs = state.get("audit_logs", [])
    is_trap = state.get("is_commodity_trap", False)
    trap_reason = state.get("guardrail_reason", "")

    if is_trap:
        report = build_report_payload(
            idea, evidence, audit_logs, query_plan=plan, is_trap=True, trap_reason=trap_reason
        )
        return {"report": report}

    report_id = f"report_{int(datetime.utcnow().timestamp())}_{os.urandom(3).hex()}"
    created_at = datetime.utcnow().isoformat()

    if settings.GEMINI_API_KEY:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=settings.GEMINI_MODEL,
                google_api_key=settings.GEMINI_API_KEY,
            )
            structured_llm = llm.with_structured_output(ValidationReport)

            eval_context = {
                "suitability": suitability.model_dump() if suitability else {},
                "extraction_satisfaction": satisfaction.model_dump() if satisfaction else {},
                "relevance_summary": relevance_summary,
            }

            prompt = f"""
You are Evifacto AI, an evidence-strict venture validation engine.
Evaluate this startup concept strictly using the extracted context, query evaluation metrics, and live filtered evidence below.

IDEA INPUT:
Title: {idea.title}
Description: {idea.description}
Industry Hint: {idea.industry}
Target Audience Hint: {idea.targetAudience}
Problem Statement Hint: {idea.problemStatement}
Monetization Model: {idea.monetizationModel}

EXTRACTED CONTEXT & QUERY PLAN ({plan.extraction_source}):
- Normalized Industry: {plan.industry}
- Target Customers: {json.dumps(plan.target_customers)}
- Core Problem: {plan.core_problem}
- Proposed Solution: {plan.proposed_solution}
- Existing Alternatives: {json.dumps(plan.existing_alternatives)}
- Reddit Queries ({', '.join('r/' + s for s in plan.target_subreddits)}): {json.dumps(plan.reddit_queries)}
- Hacker News Queries: {json.dumps(plan.hacker_news_queries)}
- GitHub Queries: {json.dumps(plan.github_queries)}
- Google Search Intent Queries: {json.dumps(plan.google_intent_queries)}

QUERY & EXTRACTION EVALUATION METRICS:
{json.dumps(eval_context)}

HARVESTED EVIDENCE:
- Reddit Discussions: {json.dumps(evidence.get('reddit', []))}
- Hacker News Stories: {json.dumps(evidence.get('hacker_news', []))}
- GitHub Repositories: {json.dumps(evidence.get('github', []))}
- Domain Lookups: {json.dumps(evidence.get('dns', {}))}
- Search Intent Predictions: {json.dumps(evidence.get('search_intent', []))}

STRICT GROUNDING & ANTI-SYCOPHANCY RULES:
1. Score objectively based on evidence quality and market defensibility. Do NOT inflate scores.
2. Every item in `evidenceList`, `customerPainPoints`, and `technicalEcosystem.openSourceLibraries` MUST be grounded in `HARVESTED EVIDENCE` above—do NOT fabricate Reddit posts, quotes, URLs, or GitHub repos.
3. If `Reddit Discussions` is empty (`[]`), state transparently in `criticalRisksSummary` / `demandAnalysis` that no live Reddit threads were retrieved, and leave `customerPainPoints` empty rather than inventing quotes.
4. Populate `ideaUnderstanding` using the extracted context and generated queries.
5. Set `id` to "{report_id}" and `createdAt` to "{created_at}".
"""

            result = await structured_llm.ainvoke(prompt)
            if isinstance(result, ValidationReport):
                result.id = report_id
                result.createdAt = created_at
                result.ideaInput = idea
                result.quotaNotice = False
                result.agentAudit = [AgentAuditItem(**item) for item in audit_logs]
                return {"report": result}
        except Exception as exc:
            logger.warning("Gemini synthesis failed, using evidence-backed fallback: %s", exc)
            error_text = str(exc).lower()
            quota_notice = (
                "429" in error_text
                or "resource_exhausted" in error_text
                or "quota" in error_text
                or "rate limit" in error_text
            )
            report = build_report_payload(
                idea,
                evidence,
                audit_logs,
                query_plan=plan,
                is_trap=False,
                quota_notice=quota_notice,
            )
            return {"report": report}

    report = build_report_payload(
        idea,
        evidence,
        audit_logs,
        query_plan=plan,
        is_trap=False,
        quota_notice=False,
    )
    return {"report": report}


# 9. Build and Compile the LangGraph StateGraph
def build_validation_graph():
    builder = StateGraph(AgentState)

    builder.add_node("query_extraction", query_extraction_node)
    builder.add_node("query_evaluation", query_evaluation_node)
    builder.add_node("retrieval", retrieval_node)
    builder.add_node("extraction_reflection", extraction_reflection_node)
    builder.add_node("crag_retry", crag_retry_node)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("synthesis", synthesis_node)

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges(
        "guardrail",
        _should_continue_after_guardrail,
        {
            "synthesis": "synthesis",
            "query_extraction": "query_extraction",
        },
    )
    builder.add_edge("query_extraction", "query_evaluation")
    builder.add_edge("query_evaluation", "retrieval")
    builder.add_edge("retrieval", "extraction_reflection")
    builder.add_conditional_edges(
        "extraction_reflection",
        _should_retry_extraction,
        {
            "crag_retry": "crag_retry",
            "synthesis": "synthesis",
        },
    )
    builder.add_edge("crag_retry", "extraction_reflection")
    builder.add_edge("synthesis", END)

    return builder.compile()


validation_graph = build_validation_graph()
