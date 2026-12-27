import json
import uuid
from typing import Dict, AsyncGenerator
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.schemas.idea import StartupIdeaInput
from app.schemas.report import ValidationReport
from app.agents.orchestrator import (
    AgentState,
    crag_retry_node,
    extraction_reflection_node,
    guardrail_node,
    query_evaluation_node,
    query_extraction_node,
    retrieval_node,
    synthesis_node,
    validation_graph,
)
from app.services.report_service import report_service

router = APIRouter(tags=["Validation"])

# In-memory session store for multi-step SSE validation handshake
pending_sessions: Dict[str, StartupIdeaInput] = {}


@router.post("/validate-init")
@router.post("/validate-start")
async def init_validation(idea: StartupIdeaInput):
    """
    Initializes a validation session and returns a validationId for EventSource SSE streaming.
    """
    if not idea.title or not idea.description:
        raise HTTPException(status_code=400, detail="Title and description are required.")

    session_id = str(uuid.uuid4())
    pending_sessions[session_id] = idea
    return {"validationId": session_id}


@router.get("/validate-stream")
async def stream_validation(validationId: str = Query(...)):
    """
    Server-Sent Events (SSE) streaming endpoint:
    Executes the real LangGraph nodes step-by-step, streaming query extraction,
    Checkpoint 1 (suitability), multi-source retrieval, Checkpoint 2 (CRAG satisfaction),
    and the final ValidationReport.
    """
    idea = pending_sessions.pop(validationId, None)
    if not idea:
        raise HTTPException(status_code=404, detail="Validation session not found or already completed.")

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            state: AgentState = {"idea": idea}

            # 0. Fail-Fast Anti-Sycophancy Guardrail
            state.update(guardrail_node(state))
            if state.get("is_commodity_trap"):
                yield f"data: {json.dumps({'stage': 'gemini_synthesis', 'status': 'active', 'logs': ['Anti-sycophancy guardrail triggered: solved commodity utility detected', 'Generating NO_GO assessment']})}\n\n"
                synth_out = await synthesis_node(state)
                report: ValidationReport = synth_out["report"]
                report_service.save(report)
                yield f"data: {json.dumps({'stage': 'gemini_synthesis', 'status': 'completed', 'logs': [], 'report': report.model_dump()})}\n\n"
                return

            # 1. Context-Aware LLM Query Extraction + Checkpoint 1 (Suitability Judge)
            yield f"data: {json.dumps({'stage': 'understanding', 'status': 'active', 'logs': [f'Analyzing startup brief for {idea.title}', 'Extracting industry, customers, core problem, and alternatives', 'Generating source-specific queries and evaluating idea alignment']})}\n\n"
            state.update(await query_extraction_node(state))
            state.update(await query_evaluation_node(state))
            plan = state["query_plan"]
            suit = state["query_suitability"]
            eval_note = (
                f"Suitability Judge ({suit.evaluation_mode}): {suit.overall_score}/100 "
                + ("(rewrote weak queries)" if suit.rewritten else "(passed)")
            )
            yield f"data: {json.dumps({'stage': 'understanding', 'status': 'active', 'logs': [f'Industry: {plan.industry} ({plan.extraction_source})', f'Core problem: {plan.core_problem}', eval_note, f'Reddit queries ({len(plan.target_subreddits)} subreddits): {plan.reddit_queries}', f'HN queries: {plan.hacker_news_queries}', f'GitHub queries: {plan.github_queries}', f'Google Intent queries: {plan.google_intent_queries}']})}\n\n"
            yield f"data: {json.dumps({'stage': 'understanding', 'status': 'completed', 'logs': []})}\n\n"

            # 2. Multi-Source Retrieval + Relevance Filter + Checkpoint 2 (CRAG Satisfaction)
            yield f"data: {json.dumps({'stage': 'google_autocomplete', 'status': 'active', 'logs': [f'Querying Google Autocomplete with {len(plan.google_intent_queries)} intent queries...']})}\n\n"
            yield f"data: {json.dumps({'stage': 'reddit_community', 'status': 'active', 'logs': [f'Searching Reddit ({plan.target_subreddits}) for pain points and alternatives...']})}\n\n"
            yield f"data: {json.dumps({'stage': 'hn_feedback', 'status': 'active', 'logs': [f'Searching Hacker News for {plan.hacker_news_queries}...']})}\n\n"
            yield f"data: {json.dumps({'stage': 'github_tech', 'status': 'active', 'logs': [f'Auditing GitHub repositories for {plan.github_queries}...']})}\n\n"
            yield f"data: {json.dumps({'stage': 'domain_check', 'status': 'active', 'logs': [f'Checking DNS availability for {plan.domain_candidates}...']})}\n\n"

            state.update(await retrieval_node(state))
            state.update(extraction_reflection_node(state))
            satisfaction = state["extraction_satisfaction"]

            if satisfaction.unsatisfied_channels:
                unsat_list = ", ".join(satisfaction.unsatisfied_channels)
                yield f"data: {json.dumps({'stage': 'gemini_synthesis', 'status': 'active', 'logs': [f'Checkpoint 2 (CRAG): unsatisfied channels [{unsat_list}], running 1 corrective rewrite & retry...']})}\n\n"
                state.update(await crag_retry_node(state))
                state.update(extraction_reflection_node(state))
                satisfaction = state["extraction_satisfaction"]

            evidence = state["evidence"]
            rel = state.get("relevance_summary", {})

            yield f"data: {json.dumps({'stage': 'google_autocomplete', 'status': 'completed', 'logs': [], 'data': evidence.get('search_intent', [])})}\n\n"

            reddit_posts = evidence.get("reddit", [])
            yield f"data: {json.dumps({'stage': 'reddit_community', 'status': 'completed', 'logs': [], 'data': {'count': len(reddit_posts), 'posts': [{'title': p.get('title', ''), 'subreddit': p.get('source', '')} for p in reddit_posts]}})}\n\n"

            hn_posts = evidence.get("hacker_news", [])
            yield f"data: {json.dumps({'stage': 'hn_feedback', 'status': 'completed', 'logs': [], 'data': {'count': len(hn_posts), 'posts': [{'title': p.get('title', ''), 'points': p.get('points', 0), 'commentsCount': p.get('comments_count', 0)} for p in hn_posts]}})}\n\n"

            gh_repos = evidence.get("github", [])
            yield f"data: {json.dumps({'stage': 'github_tech', 'status': 'completed', 'logs': [], 'data': {'repos': [{'name': r.get('repo_name', ''), 'stars': r.get('stars', 0), 'language': r.get('language', '')} for r in gh_repos]}})}\n\n"

            dns_tld = evidence.get("dns", {}).get("tld_status", {})
            yield f"data: {json.dumps({'stage': 'domain_check', 'status': 'completed', 'logs': [], 'data': [{'domain': dom, 'available': status == 'AVAILABLE'} for dom, status in dns_tld.items()]})}\n\n"

            # 3. Anti-Sycophancy Guardrail & Grounded Synthesis
            filter_mode = rel.get("filter_mode", "heuristic")
            kept_total = sum(rel.get("kept_counts", {}).values())
            raw_total = sum(rel.get("raw_counts", {}).values())
            sat_pct = int(satisfaction.overall_satisfaction_rate * 100)
            yield f"data: {json.dumps({'stage': 'gemini_synthesis', 'status': 'active', 'logs': [f'Relevance filter ({filter_mode}) kept {kept_total} of {raw_total} results', f'Checkpoint 2 satisfaction: {sat_pct}% active channels satisfied', 'Synthesizing evidence-grounded validation report']})}\n\n"
            synth_out = await synthesis_node(state)
            report: ValidationReport = synth_out["report"]

            report_service.save(report)

            final_payload = {
                "stage": "gemini_synthesis",
                "status": "completed",
                "logs": [],
                "report": report.model_dump(),
            }
            yield f"data: {json.dumps(final_payload)}\n\n"

        except Exception as e:
            err_payload = {"error": f"Validation failed: {str(e)}"}
            yield f"data: {json.dumps(err_payload)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/validate", response_model=ValidationReport)
async def validate_direct(idea: StartupIdeaInput):
    """
    Direct synchronous REST validation endpoint:
    Executes the LangGraph StateGraph directly and returns the completed ValidationReport.
    """
    result = await validation_graph.ainvoke({"idea": idea})
    report: ValidationReport = result["report"]
    report_service.save(report)
    return report
