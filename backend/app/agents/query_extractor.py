import logging
import re
from typing import List

from app.config import settings
from app.schemas.idea import StartupIdeaInput
from app.schemas.query_plan import QueryExtractionPlan

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "into", "is", "it", "of", "on", "or", "our", "that", "the", "their",
    "this", "to", "using", "via", "with", "your", "app", "platform", "tool",
    "system", "software", "solution", "ai", "ml", "saas", "startup", "pro",
}


def _dedupe_clean(items: List[str], limit: int = 3) -> List[str]:
    seen = set()
    cleaned: List[str] = []
    for raw in items or []:
        text = " ".join(str(raw).strip().split())
        if not text:
            continue
        key = text.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def _clean_subreddits(subreddits: List[str], limit: int = 3) -> List[str]:
    stripped = [re.sub(r"^/?r/", "", s.strip(), flags=re.IGNORECASE) for s in (subreddits or [])]
    valid = [re.sub(r"[^A-Za-z0-9_]", "", s) for s in stripped if s]
    return _dedupe_clean(valid, limit=limit) or ["SaaS", "startups"]


def _clean_domain_stem(raw: str) -> str:
    return "".join(c for c in raw.lower() if c.isalnum() or c == "-")


def _extract_core_terms(idea: StartupIdeaInput, max_terms: int = 5) -> List[str]:
    """Extract meaningful non-filler tokens from user-provided idea fields."""
    combined = " ".join([
        idea.problemStatement or "",
        idea.description or "",
        idea.title or "",
        idea.targetAudience or "",
    ])
    tokens = re.findall(r"[a-zA-Z0-9]{3,}", combined.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return _dedupe_clean(filtered, limit=max_terms)


def build_heuristic_query_plan(idea: StartupIdeaInput) -> QueryExtractionPlan:
    """Deterministic fallback query extractor when LLM extraction is unavailable."""
    keywords = _dedupe_clean(idea.keywords or [], limit=3)
    core_terms = _extract_core_terms(idea, max_terms=5)
    base_phrase = keywords[0] if keywords else (" ".join(core_terms[:3]) or idea.title.strip())
    short_topic = " ".join(core_terms[:2]) or base_phrase
    audience = (idea.targetAudience or "").strip()
    industry = (idea.industry or "B2B SaaS").strip()

    reddit_queries = _dedupe_clean([
        f"{short_topic} problems",
        f"{base_phrase} alternatives",
        f"manual {short_topic} frustrating" if short_topic else f"{base_phrase} complaints",
    ])
    hn_queries = _dedupe_clean([
        base_phrase,
        f"{short_topic} automation",
        f"{short_topic} software",
    ])
    github_queries = _dedupe_clean([
        f"{short_topic} python",
        f"{short_topic} parser" if "data" in short_topic or "doc" in short_topic else f"{short_topic} api",
        short_topic,
    ])
    google_queries = _dedupe_clean([
        f"{base_phrase} software",
        f"best {short_topic} tools",
        f"{short_topic} pricing",
    ])

    domain_stem = _clean_domain_stem(idea.title) or _clean_domain_stem(short_topic) or "startup"
    subreddits = ["SaaS", "startups"]
    if "health" in industry.lower() or "dental" in short_topic or "clinic" in short_topic:
        subreddits = ["healthIT", "smallbusiness", "SaaS"]
    elif "legal" in industry.lower() or "contract" in short_topic:
        subreddits = ["smallbusiness", "legaladvice", "SaaS"]
    elif "dev" in industry.lower() or "devops" in industry.lower():
        subreddits = ["devops", "ExperiencedDevs", "SaaS"]

    return QueryExtractionPlan(
        industry=industry,
        target_customers=[audience] if audience else ["SMBs and domain operators"],
        core_problem=(idea.problemStatement or idea.description[:180]).strip(),
        proposed_solution=idea.description[:180].strip(),
        market_category=industry,
        existing_alternatives=["Manual spreadsheets", "Legacy enterprise tools"],
        reddit_queries=reddit_queries,
        target_subreddits=subreddits,
        hacker_news_queries=hn_queries,
        github_queries=github_queries,
        google_intent_queries=google_queries,
        domain_candidates=[domain_stem],
        extraction_source="heuristic_fallback",
    )


def normalize_query_plan(plan: QueryExtractionPlan, fallback: QueryExtractionPlan) -> QueryExtractionPlan:
    """Ensure every source has concise, non-empty, deduplicated queries."""
    domains = [_clean_domain_stem(d) for d in (plan.domain_candidates or [])]
    domains = _dedupe_clean([d for d in domains if d], limit=2) or fallback.domain_candidates

    return QueryExtractionPlan(
        industry=plan.industry.strip() or fallback.industry,
        target_customers=_dedupe_clean(plan.target_customers, limit=4) or fallback.target_customers,
        core_problem=plan.core_problem.strip() or fallback.core_problem,
        proposed_solution=plan.proposed_solution.strip() or fallback.proposed_solution,
        market_category=plan.market_category.strip() or fallback.market_category,
        existing_alternatives=_dedupe_clean(plan.existing_alternatives, limit=4) or fallback.existing_alternatives,
        reddit_queries=_dedupe_clean(plan.reddit_queries, limit=3) or fallback.reddit_queries,
        target_subreddits=_clean_subreddits(plan.target_subreddits, limit=3),
        hacker_news_queries=_dedupe_clean(plan.hacker_news_queries, limit=3) or fallback.hacker_news_queries,
        github_queries=_dedupe_clean(plan.github_queries, limit=2) or fallback.github_queries,
        google_intent_queries=_dedupe_clean(plan.google_intent_queries, limit=3) or fallback.google_intent_queries,
        domain_candidates=domains,
        extraction_source=plan.extraction_source,
    )


async def extract_query_plan(idea: StartupIdeaInput) -> QueryExtractionPlan:
    """
    Use the configured Gemini LLM to parse a startup brief (structured or free-form)
    into structured context and targeted per-source search queries.
    """
    fallback = build_heuristic_query_plan(idea)
    if not settings.GEMINI_API_KEY:
        return fallback

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
        )
        structured_llm = llm.with_structured_output(QueryExtractionPlan)

        prompt = f"""
You are a Venture Market Research Query Planner.
Analyze the startup brief below and produce:
1) Structured context (`industry`, `target_customers`, `core_problem`, `proposed_solution`, `market_category`, `existing_alternatives`).
2) Source-specific search queries tailored to how real users and developers write on each platform.

STARTUP BRIEF:
- Title / Name: {idea.title}
- Description: {idea.description}
- Industry Hint: {idea.industry or "Unspecified"}
- Target Audience Hint: {idea.targetAudience or "Unspecified"}
- Problem Statement Hint: {idea.problemStatement or "Unspecified"}
- Monetization Hint: {idea.monetizationModel or "Unspecified"}
- User Keyword Hints: {", ".join(idea.keywords or []) or "None"}

STRICT QUERY RULES:
1. NEVER use the fictional startup brand name (`{idea.title}`) in Reddit, Hacker News, GitHub, or Google Intent queries unless it is a common generic noun. Search for the underlying problem, workflow, category, or competitors instead.
2. Keep every search query SHORT (2 to 5 words) with plain keywords—no long sentences, no quotes, and no complex boolean operators.
3. `reddit_queries` (2-3 queries): Focus on customer pain points, manual workarounds, frustrations, or `"<competitor> alternative"` phrasing. Pick 2-3 `target_subreddits` (without `r/`) where the target customers actually hang out (plus `SaaS` or `startups` only if relevant).
4. `hacker_news_queries` (2-3 queries): Focus on industry trends, software categories, or technical/market debates.
5. `github_queries` (2 queries): Focus on concrete technical building blocks, open-source libraries, parsers, SDKs, or protocols needed to build the solution—NOT business/marketing jargon.
6. `google_intent_queries` (2-3 queries): Focus on buyer-intent search phrases people type when looking for a solution or pricing.
7. `domain_candidates` (1-2 items): Clean lowercase alphanumeric stems derived from `{idea.title}`.
8. Treat user keyword hints as optional clues—replace vague hints (like "AI" or "app") with specific domain queries.
"""
        result = await structured_llm.ainvoke(prompt)
        if isinstance(result, QueryExtractionPlan):
            result.extraction_source = "llm"
            return normalize_query_plan(result, fallback)
    except Exception as exc:
        logger.warning("LLM query extraction failed, using heuristic fallback: %s", exc)

    return fallback
