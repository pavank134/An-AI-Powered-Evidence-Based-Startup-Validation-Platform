import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.agents.query_extractor import build_heuristic_query_plan, normalize_query_plan
from app.config import settings
from app.schemas.idea import StartupIdeaInput
from app.schemas.query_plan import (
    ChannelExtractionMetrics,
    ChannelName,
    ExtractionSatisfactionResult,
    QueryExtractionPlan,
    QuerySuitabilityResult,
)

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "into",
    "using", "have", "will", "are", "was", "were", "what", "when", "how",
    "about", "more", "than", "software", "tool", "tools", "platform", "app",
    "ai", "ml", "saas", "startup", "solution", "system",
}


class ChannelQueryPatch(BaseModel):
    """Targeted query rewrite payload for weak or unsatisfied channels."""

    reddit_queries: Optional[List[str]] = Field(default=None)
    target_subreddits: Optional[List[str]] = Field(default=None)
    hacker_news_queries: Optional[List[str]] = Field(default=None)
    github_queries: Optional[List[str]] = Field(default=None)
    google_intent_queries: Optional[List[str]] = Field(default=None)


def _domain_tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-zA-Z0-9]{3,}", (text or "").lower()) if t not in _STOPWORDS}


def _channel_alignment_score(queries: List[str], ref_tokens: set, title_tokens: set) -> int:
    if not queries:
        return 0
    if not ref_tokens:
        return 75
    scores: List[int] = []
    for q in queries:
        q_tokens = _domain_tokens(q)
        if not q_tokens:
            scores.append(20)
            continue
        if title_tokens and q_tokens <= title_tokens:
            scores.append(25)
            continue
        overlap = q_tokens & ref_tokens
        ratio = len(overlap) / max(min(len(q_tokens), 3), 1)
        scores.append(int(35 + min(ratio, 1.0) * 65))
    return int(sum(scores) / len(scores))


def _heuristic_suitability(idea: StartupIdeaInput, plan: QueryExtractionPlan) -> QuerySuitabilityResult:
    ref_tokens = _domain_tokens(
        f"{idea.title} {idea.description} {idea.problemStatement or ''} {idea.targetAudience or ''} "
        f"{plan.industry} {plan.core_problem} {plan.proposed_solution}"
    )
    title_tokens = _domain_tokens(idea.title)

    rd = _channel_alignment_score(plan.reddit_queries, ref_tokens, title_tokens)
    hn = _channel_alignment_score(plan.hacker_news_queries, ref_tokens, title_tokens)
    gh = _channel_alignment_score(plan.github_queries, ref_tokens, title_tokens)
    gg = _channel_alignment_score(plan.google_intent_queries, ref_tokens, title_tokens)

    weak: List[ChannelName] = []
    if rd < 65:
        weak.append("reddit")
    if hn < 65:
        weak.append("hacker_news")
    if gh < 65:
        weak.append("github")
    if gg < 65:
        weak.append("google_intent")

    overall = int((rd + hn + gh + gg) / 4)
    suitable = overall >= 70 and not weak
    critique = (
        "All source queries align with the startup problem, audience, and platform roles."
        if suitable
        else f"Weak domain alignment detected in: {', '.join(weak)}."
    )
    return QuerySuitabilityResult(
        overall_score=overall,
        is_suitable=suitable,
        reddit_fit_score=rd,
        hn_fit_score=hn,
        github_fit_score=gh,
        google_fit_score=gg,
        weak_channels=weak,
        critique=critique,
        rewritten=False,
        evaluation_mode="heuristic",
    )


def _apply_patch(plan: QueryExtractionPlan, patch: ChannelQueryPatch, channels: List[ChannelName], fallback: QueryExtractionPlan) -> QueryExtractionPlan:
    updated = plan.model_copy(deep=True)
    if "reddit" in channels:
        if patch.reddit_queries:
            updated.reddit_queries = patch.reddit_queries
        if patch.target_subreddits:
            updated.target_subreddits = patch.target_subreddits
    if "hacker_news" in channels and patch.hacker_news_queries:
        updated.hacker_news_queries = patch.hacker_news_queries
    if "github" in channels and patch.github_queries:
        updated.github_queries = patch.github_queries
    if "google_intent" in channels and patch.google_intent_queries:
        updated.google_intent_queries = patch.google_intent_queries
    return normalize_query_plan(updated, fallback)


async def _rewrite_weak_channels(
    idea: StartupIdeaInput,
    plan: QueryExtractionPlan,
    suitability: QuerySuitabilityResult,
) -> QueryExtractionPlan:
    fallback = build_heuristic_query_plan(idea)
    weak = suitability.weak_channels or ["reddit", "hacker_news", "github", "google_intent"]

    if not settings.GEMINI_API_KEY:
        patch = ChannelQueryPatch(
            reddit_queries=fallback.reddit_queries if "reddit" in weak else None,
            target_subreddits=fallback.target_subreddits if "reddit" in weak else None,
            hacker_news_queries=fallback.hacker_news_queries if "hacker_news" in weak else None,
            github_queries=fallback.github_queries if "github" in weak else None,
            google_intent_queries=fallback.google_intent_queries if "google_intent" in weak else None,
        )
        return _apply_patch(plan, patch, weak, fallback)

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
        )
        structured_llm = llm.with_structured_output(ChannelQueryPatch)

        prompt = f"""
You are fixing weak search queries flagged by a Query Suitability Judge.
Rewrite ONLY the queries for the weak channels listed below so they directly match the startup idea and each platform's purpose.

STARTUP BRIEF:
- Title: {idea.title}
- Description: {idea.description}
- Industry: {plan.industry}
- Target Customers: {", ".join(plan.target_customers)}
- Core Problem: {plan.core_problem}
- Proposed Solution: {plan.proposed_solution}

CURRENT QUERY PLAN:
{plan.model_dump_json(indent=2)}

WEAK CHANNELS TO FIX: {json.dumps(weak)}
JUDGE CRITIQUE: {suitability.critique}

RULES:
- Keep every query concise (2-5 words), plain keywords, no fictional brand name (`{idea.title}`).
- Reddit: customer pain points, workarounds, or competitor alternatives + relevant `target_subreddits` (no `r/`).
- Hacker News: software/market category or technical debate.
- GitHub: technical primitives, parsers, SDKs, or open-source building blocks (never marketing buzzwords).
- Google Intent: buyer-intent software/pricing queries.
"""
        patch = await structured_llm.ainvoke(prompt)
        if isinstance(patch, ChannelQueryPatch):
            return _apply_patch(plan, patch, weak, fallback)
    except Exception as exc:
        logger.warning("Checkpoint 1 rewrite failed, applying heuristic repair: %s", exc)

    patch = ChannelQueryPatch(
        reddit_queries=fallback.reddit_queries if "reddit" in weak else None,
        target_subreddits=fallback.target_subreddits if "reddit" in weak else None,
        hacker_news_queries=fallback.hacker_news_queries if "hacker_news" in weak else None,
        github_queries=fallback.github_queries if "github" in weak else None,
        google_intent_queries=fallback.google_intent_queries if "google_intent" in weak else None,
    )
    return _apply_patch(plan, patch, weak, fallback)


async def evaluate_and_refine_query_plan(
    idea: StartupIdeaInput,
    plan: QueryExtractionPlan,
) -> Tuple[QueryExtractionPlan, QuerySuitabilityResult]:
    """
    Checkpoint 1 (Pre-Search): Evaluate whether the extracted queries truly fit the
    startup brief (problem, audience, platform role). Rewrite weak channels once if needed.
    """
    suitability = _heuristic_suitability(idea, plan)

    if settings.GEMINI_API_KEY:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=settings.GEMINI_MODEL,
                google_api_key=settings.GEMINI_API_KEY,
            )
            structured_llm = llm.with_structured_output(QuerySuitabilityResult)

            prompt = f"""
You are a Query Suitability Judge evaluating whether extracted search queries actually fit a startup idea BEFORE external searches run.

STARTUP BRIEF:
- Title: {idea.title}
- Description: {idea.description}
- Industry Hint: {idea.industry or "Unspecified"}
- Target Audience Hint: {idea.targetAudience or "Unspecified"}
- Problem Statement Hint: {idea.problemStatement or "Unspecified"}

EXTRACTED CONTEXT & QUERIES TO GRADE:
{plan.model_dump_json(indent=2)}

EVALUATION RUBRIC:
1. Problem & Customer Alignment (`reddit_fit_score`, `google_fit_score`):
   - Do Reddit queries and `target_subreddits` match where THESE target customers complain or look for workarounds?
   - Do Google queries match how buyers search for THIS solution?
2. Platform Purpose Fit (`hn_fit_score`, `github_fit_score`):
   - Do Hacker News queries fit the market/tech category for THIS startup?
   - Do GitHub queries target concrete technical building blocks/libraries for THIS solution (NOT vague marketing terms or unrelated domains)?
3. No Brand Leakage or Drift:
   - Reject queries that search for the fictional brand name `{idea.title}` or drift into unrelated topics.

Mark `is_suitable = True` only if `overall_score >= 70` and every channel fits the idea (`weak_channels` empty).
If ANY channel is weak (`is_suitable = False` or `weak_channels` non-empty), ALSO populate the corresponding `revised_*` fields with improved 2-5 word queries (and non-brand subreddits) that directly fit the startup brief.
Set `evaluation_mode` to "llm_judge" and `rewritten` to false.
"""
            judge_res = await structured_llm.ainvoke(prompt)
            if isinstance(judge_res, QuerySuitabilityResult):
                judge_res.evaluation_mode = "llm_judge"
                judge_res.rewritten = False
                suitability = judge_res
        except Exception as exc:
            logger.warning("LLM suitability judge failed, using heuristic suitability: %s", exc)

    if not suitability.is_suitable or suitability.overall_score < 70 or suitability.weak_channels:
        if not suitability.weak_channels:
            weak_candidates: List[ChannelName] = []
            if suitability.reddit_fit_score < 70:
                weak_candidates.append("reddit")
            if suitability.hn_fit_score < 70:
                weak_candidates.append("hacker_news")
            if suitability.github_fit_score < 70:
                weak_candidates.append("github")
            if suitability.google_fit_score < 70:
                weak_candidates.append("google_intent")
            suitability.weak_channels = weak_candidates or ["reddit", "hacker_news", "github", "google_intent"]

        inline_patch = ChannelQueryPatch(
            reddit_queries=suitability.revised_reddit_queries,
            target_subreddits=suitability.revised_target_subreddits,
            hacker_news_queries=suitability.revised_hacker_news_queries,
            github_queries=suitability.revised_github_queries,
            google_intent_queries=suitability.revised_google_intent_queries,
        )
        has_inline = any([
            "reddit" in suitability.weak_channels and inline_patch.reddit_queries,
            "hacker_news" in suitability.weak_channels and inline_patch.hacker_news_queries,
            "github" in suitability.weak_channels and inline_patch.github_queries,
            "google_intent" in suitability.weak_channels and inline_patch.google_intent_queries,
        ])
        if has_inline:
            refined_plan = _apply_patch(plan, inline_patch, suitability.weak_channels, build_heuristic_query_plan(idea))
        else:
            refined_plan = await _rewrite_weak_channels(idea, plan, suitability)
        suitability.rewritten = True
        return refined_plan, suitability

    return plan, suitability


def evaluate_extraction_satisfaction(
    evidence: Dict[str, Any],
    relevance_summary: Dict[str, Any],
    retried_channels: Optional[List[ChannelName]] = None,
    prior_unsatisfied: Optional[List[ChannelName]] = None,
) -> ExtractionSatisfactionResult:
    """
    Checkpoint 2 (Post-Search / CRAG): Compute Context Precision and decide whether each
    active channel extracted usable relevant content.
    """
    raw_counts = relevance_summary.get("raw_counts", {})
    reddit_configured = bool(settings.TAVILY_API_KEY or settings.SERPER_API_KEY)

    channel_metrics: Dict[ChannelName, ChannelExtractionMetrics] = {}
    satisfied: List[ChannelName] = []
    unsatisfied: List[ChannelName] = []

    for ch in ("hacker_news", "github", "reddit"):
        raw = int(raw_counts.get(ch, len(evidence.get(ch, []))))
        kept = len(evidence.get(ch, []))
        precision = round(kept / raw, 2) if raw > 0 else 0.0

        if ch == "reddit" and raw == 0 and not reddit_configured:
            status = "blocked_or_unconfigured"
        elif kept >= 1:
            status = "satisfied"
            satisfied.append(ch)
        else:
            status = "unsatisfied"
            unsatisfied.append(ch)

        channel_metrics[ch] = ChannelExtractionMetrics(
            raw_hits=raw,
            relevant_hits=kept,
            context_precision=precision,
            status=status,  # type: ignore[arg-type]
        )

    intent_hits = len(evidence.get("search_intent", []))
    if intent_hits >= 1:
        satisfied.append("google_intent")
        intent_status = "satisfied"
    else:
        unsatisfied.append("google_intent")
        intent_status = "unsatisfied"

    channel_metrics["google_intent"] = ChannelExtractionMetrics(
        raw_hits=intent_hits,
        relevant_hits=intent_hits,
        context_precision=1.0 if intent_hits > 0 else 0.0,
        status=intent_status,  # type: ignore[arg-type]
    )

    active_total = len(satisfied) + len(unsatisfied)
    satisfaction_rate = round(len(satisfied) / active_total, 2) if active_total > 0 else 1.0

    retried = list(retried_channels or [])
    recovered = [ch for ch in (prior_unsatisfied or []) if ch in satisfied]

    return ExtractionSatisfactionResult(
        channel_metrics=channel_metrics,
        satisfied_channels=satisfied,
        unsatisfied_channels=unsatisfied,
        overall_satisfaction_rate=satisfaction_rate,
        retry_triggered=bool(retried),
        retried_channels=retried,
        recovered_channels=recovered,
    )


async def rewrite_unsatisfied_queries(
    idea: StartupIdeaInput,
    plan: QueryExtractionPlan,
    unsatisfied_channels: List[ChannelName],
    relevance_summary: Dict[str, Any],
) -> QueryExtractionPlan:
    """
    CRAG Corrective Rewrite: Broaden or re-angle queries for channels that returned
    0 relevant items on the first retrieval pass.
    """
    fallback = build_heuristic_query_plan(idea)
    raw_counts = relevance_summary.get("raw_counts", {})
    failure_context = {
        ch: (
            "All retrieved results were filtered out as off-topic"
            if raw_counts.get(ch, 0) > 0
            else "Queries returned 0 search hits (too narrow or specific)"
        )
        for ch in unsatisfied_channels
    }

    if settings.GEMINI_API_KEY:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=settings.GEMINI_MODEL,
                google_api_key=settings.GEMINI_API_KEY,
            )
            structured_llm = llm.with_structured_output(ChannelQueryPatch)

            prompt = f"""
You are performing a Corrective RAG (CRAG) query rewrite because the initial search queries failed to extract relevant content for specific channels.

STARTUP BRIEF:
- Title: {idea.title}
- Description: {idea.description}
- Industry: {plan.industry}
- Core Problem: {plan.core_problem}
- Proposed Solution: {plan.proposed_solution}

FAILED CHANNELS & WHY THEY FAILED:
{json.dumps(failure_context, indent=2)}

PREVIOUS QUERIES:
{plan.model_dump_json(indent=2)}

REWRITE RULES:
- Rewrite ONLY the queries for {json.dumps(unsatisfied_channels)}.
- If a channel returned 0 hits, broaden to simpler 2-3 word industry/problem/tech keywords that actually exist in real posts or repos.
- If a channel returned off-topic hits, make the terms more domain-specific to `{plan.industry}` and `{plan.core_problem}`.
- Never use `{idea.title}`.
"""
            patch = await structured_llm.ainvoke(prompt)
            if isinstance(patch, ChannelQueryPatch):
                return _apply_patch(plan, patch, unsatisfied_channels, fallback)
        except Exception as exc:
            logger.warning("CRAG corrective rewrite failed, using heuristic fallback: %s", exc)

    patch = ChannelQueryPatch(
        reddit_queries=fallback.reddit_queries if "reddit" in unsatisfied_channels else None,
        target_subreddits=fallback.target_subreddits if "reddit" in unsatisfied_channels else None,
        hacker_news_queries=fallback.hacker_news_queries if "hacker_news" in unsatisfied_channels else None,
        github_queries=fallback.github_queries if "github" in unsatisfied_channels else None,
        google_intent_queries=fallback.google_intent_queries if "google_intent" in unsatisfied_channels else None,
    )
    return _apply_patch(plan, patch, unsatisfied_channels, fallback)
