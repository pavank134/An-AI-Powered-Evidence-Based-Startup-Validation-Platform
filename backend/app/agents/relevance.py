import json
import logging
import re
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field

from app.config import settings
from app.schemas.idea import StartupIdeaInput
from app.schemas.query_plan import QueryExtractionPlan

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "into",
    "using", "have", "will", "are", "was", "were", "what", "when", "how",
    "about", "more", "than", "software", "tool", "tools", "platform", "app",
}


class RelevanceDecision(BaseModel):
    id: str = Field(..., description="Candidate item identifier")
    keep: bool = Field(..., description="True only if the result is genuinely relevant to the startup problem/domain")
    relevance_score: int = Field(..., ge=0, le=100, description="Relevance score from 0 to 100")
    reason: str = Field(..., description="Brief explanation for keeping or rejecting")


class RelevanceBatchResult(BaseModel):
    decisions: List[RelevanceDecision] = Field(default_factory=list)


def _reference_tokens(idea: StartupIdeaInput, plan: QueryExtractionPlan) -> set:
    text = " ".join([
        plan.industry,
        plan.core_problem,
        plan.proposed_solution,
        " ".join(plan.target_customers),
        " ".join(plan.existing_alternatives),
        idea.description,
    ])
    tokens = re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def _heuristic_score(item_text: str, ref_tokens: set) -> int:
    if not ref_tokens:
        return 60
    item_tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", item_text.lower()))
    overlap = item_tokens & ref_tokens
    if not overlap:
        return 15
    ratio = min(len(overlap) / max(min(len(ref_tokens), 8), 1), 1.0)
    return int(40 + ratio * 60)


async def filter_relevant_evidence(
    idea: StartupIdeaInput,
    plan: QueryExtractionPlan,
    raw_evidence: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Scores and filters retrieved evidence against the extracted startup context so
    off-topic hits from broad keyword searches do not pollute final synthesis.
    """
    ref_tokens = _reference_tokens(idea, plan)
    candidates: List[Dict[str, Any]] = []
    item_lookup: Dict[str, Tuple[str, Dict[str, Any]]] = {}

    for channel, text_fn in [
        ("reddit", lambda x: f"{x.get('title', '')} {x.get('snippet', '')} {x.get('source', '')}"),
        ("hacker_news", lambda x: f"{x.get('title', '')}"),
        ("github", lambda x: f"{x.get('repo_name', '')} {x.get('description', '')} {x.get('language', '')}"),
    ]:
        for idx, item in enumerate(raw_evidence.get(channel, [])):
            cid = f"{channel}_{idx}"
            text = text_fn(item)
            score = _heuristic_score(text, ref_tokens)
            item_copy = dict(item)
            item_copy["relevance_score"] = score
            item_copy["relevance_reason"] = "Keyword/domain overlap"
            item_lookup[cid] = (channel, item_copy)
            candidates.append({
                "id": cid,
                "channel": channel,
                "query_used": item.get("query_used", ""),
                "text": text[:300],
            })

    decisions_by_id: Dict[str, RelevanceDecision] = {}
    filter_mode = "heuristic"

    if candidates and settings.GEMINI_API_KEY:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=settings.GEMINI_MODEL,
                google_api_key=settings.GEMINI_API_KEY,
            )
            structured_llm = llm.with_structured_output(RelevanceBatchResult)

            prompt = f"""
You are a strict research relevance filter.
Decide which retrieved search results are genuinely relevant to validating this startup concept.
Reject clearly off-topic results (e.g., unrelated acronyms, generic tutorials, unrelated industries).

TARGET CONTEXT:
- Industry: {plan.industry}
- Target Customers: {", ".join(plan.target_customers)}
- Core Problem: {plan.core_problem}
- Proposed Solution: {plan.proposed_solution}

CANDIDATES:
{json.dumps(candidates, indent=2)}

Return a decision (`id`, `keep`, `relevance_score`, `reason`) for every candidate ID.
"""
            result = await structured_llm.ainvoke(prompt)
            if isinstance(result, RelevanceBatchResult) and result.decisions:
                decisions_by_id = {d.id: d for d in result.decisions}
                filter_mode = "llm"
        except Exception as exc:
            logger.warning("LLM relevance filter failed, using heuristic overlap filter: %s", exc)

    filtered: Dict[str, Any] = {
        "reddit": [],
        "hacker_news": [],
        "github": [],
        "dns": raw_evidence.get("dns", {}),
        "search_intent": raw_evidence.get("search_intent", []),
    }

    dropped_counts = {"reddit": 0, "hacker_news": 0, "github": 0}
    for cid, (channel, item_copy) in item_lookup.items():
        decision = decisions_by_id.get(cid)
        if decision is not None:
            item_copy["relevance_score"] = decision.relevance_score
            item_copy["relevance_reason"] = decision.reason
            keep = decision.keep and decision.relevance_score >= 35
        else:
            keep = item_copy["relevance_score"] >= 40

        if keep:
            filtered[channel].append(item_copy)
        else:
            dropped_counts[channel] += 1

    for ch in ("reddit", "hacker_news", "github"):
        filtered[ch].sort(key=lambda x: x.get("relevance_score", 0), reverse=True)

    summary = {
        "filter_mode": filter_mode,
        "raw_counts": {ch: len(raw_evidence.get(ch, [])) for ch in ("reddit", "hacker_news", "github")},
        "kept_counts": {ch: len(filtered.get(ch, [])) for ch in ("reddit", "hacker_news", "github")},
        "dropped_counts": dropped_counts,
    }
    return filtered, summary
