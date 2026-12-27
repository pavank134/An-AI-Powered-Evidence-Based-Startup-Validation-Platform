"""
Unit & Integration Tests for the Context-Aware LLM Query Extractor & Relevance Filter
"""

import sys
import os
import asyncio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.schemas.idea import StartupIdeaInput
from app.schemas.query_plan import QueryExtractionPlan
from app.agents.query_extractor import build_heuristic_query_plan, extract_query_plan
from app.agents.query_evaluator import (
    evaluate_and_refine_query_plan,
    evaluate_extraction_satisfaction,
    rewrite_unsatisfied_queries,
)
from app.agents.relevance import filter_relevant_evidence


async def run_query_extractor_tests():
    print("Testing Context-Aware Query Extractor & Relevance Filter...\n")

    # 1. Heuristic fallback handles messy/brand-only input without returning vague brand-name queries
    messy_idea = StartupIdeaInput(
        title="LexiGuard AI",
        description="Freelancers and small agencies waste hours manually reviewing vendor NDAs and miss risky indemnity clauses.",
        industry="",
        targetAudience="",
        keywords=[],
    )
    heuristic_plan = build_heuristic_query_plan(messy_idea)
    assert isinstance(heuristic_plan, QueryExtractionPlan)
    assert heuristic_plan.extraction_source == "heuristic_fallback"
    assert len(heuristic_plan.reddit_queries) >= 1
    assert len(heuristic_plan.hacker_news_queries) >= 1
    assert len(heuristic_plan.github_queries) >= 1
    assert len(heuristic_plan.google_intent_queries) >= 1
    assert heuristic_plan.reddit_queries != heuristic_plan.github_queries
    print("[PASS] Heuristic fallback generated distinct per-source queries.")

    # 2. LLM Query Extraction produces context-aware, non-brand, source-specific queries
    extracted_plan = await extract_query_plan(messy_idea)
    assert isinstance(extracted_plan, QueryExtractionPlan)
    assert extracted_plan.industry
    assert extracted_plan.core_problem
    assert len(extracted_plan.target_customers) >= 1
    assert len(extracted_plan.reddit_queries) >= 1
    assert len(extracted_plan.target_subreddits) >= 1
    assert all("lexiguard" not in q.lower() for q in extracted_plan.reddit_queries)
    assert all("lexiguard" not in q.lower() for q in extracted_plan.github_queries)
    print(f"[PASS] Query Extractor ({extracted_plan.extraction_source}) industry='{extracted_plan.industry}'")
    print("       Reddit:", extracted_plan.reddit_queries, "subreddits:", extracted_plan.target_subreddits)
    print("       HN:", extracted_plan.hacker_news_queries)
    print("       GitHub:", extracted_plan.github_queries)
    print("       Google Intent:", extracted_plan.google_intent_queries)

    # 3. Relevance Filter drops off-topic results
    raw_evidence = {
        "reddit": [
            {
                "source": "r/freelance",
                "title": "How do you review client NDA contracts without paying $500 to a lawyer?",
                "snippet": "I spend hours reading indemnity clauses in vendor agreements.",
                "upvotes": 42,
                "comments": 15,
                "url": "https://reddit.com/r/freelance/comments/abc",
                "query_used": extracted_plan.reddit_queries[0],
            },
            {
                "source": "r/gaming",
                "title": "Best controller sensitivity settings for competitive FPS",
                "snippet": "Looking for mouse DPI and deadzone tips.",
                "upvotes": 100,
                "comments": 30,
                "url": "https://reddit.com/r/gaming/comments/xyz",
                "query_used": "settings",
            },
        ],
        "hacker_news": [],
        "github": [],
        "dns": {},
        "search_intent": [],
    }
    filtered, summary = await filter_relevant_evidence(messy_idea, extracted_plan, raw_evidence)
    kept_urls = [item["url"] for item in filtered["reddit"]]
    assert "https://reddit.com/r/freelance/comments/abc" in kept_urls
    assert "https://reddit.com/r/gaming/comments/xyz" not in kept_urls
    print(f"[PASS] Relevance Filter ({summary['filter_mode']}) kept {summary['kept_counts']['reddit']}/{summary['raw_counts']['reddit']} Reddit items.")

    # 4. Checkpoint 1: Query Suitability Judge catches and rewrites an unsuitable/off-topic query plan
    bad_plan = QueryExtractionPlan(
        industry="Legal Tech",
        target_customers=["Freelancers"],
        core_problem="Manual NDA review and missed liability clauses",
        proposed_solution="Automated NDA contract risk scanner",
        market_category="B2B SaaS",
        existing_alternatives=["Manual review", "Lawyers"],
        reddit_queries=["LexiGuard AI", "best video games"],
        target_subreddits=["gaming"],
        hacker_news_queries=["cooking recipes"],
        github_queries=["LexiGuard AI marketing"],
        google_intent_queries=["LexiGuard AI"],
        domain_candidates=["lexiguardai"],
        extraction_source="llm",
    )
    repaired_plan, suitability = await evaluate_and_refine_query_plan(messy_idea, bad_plan)
    assert suitability.rewritten is True
    assert suitability.is_suitable is False or len(suitability.weak_channels) >= 1
    assert "gaming" not in [s.lower() for s in repaired_plan.target_subreddits]
    assert all("lexiguard" not in q.lower() for q in repaired_plan.reddit_queries)
    print(
        f"[PASS] Checkpoint 1 ({suitability.evaluation_mode}): caught weak plan "
        f"(score {suitability.overall_score}/100) and rewrote weak channels {suitability.weak_channels}."
    )

    # 5. Checkpoint 2: Content Extraction Satisfaction detects unsatisfied channel & triggers corrective rewrite
    weak_evidence = {
        "reddit": [],
        "hacker_news": [],
        "github": [{"repo_name": "org/contract-nlp", "stars": 200, "language": "Python", "description": "Contract NLP"}],
        "search_intent": ["nda review software"],
    }
    weak_rel = {"raw_counts": {"reddit": 0, "hacker_news": 4, "github": 1}, "kept_counts": {"reddit": 0, "hacker_news": 0, "github": 1}}
    sat_before = evaluate_extraction_satisfaction(weak_evidence, weak_rel)
    assert "hacker_news" in sat_before.unsatisfied_channels
    assert sat_before.channel_metrics["hacker_news"].context_precision == 0.0
    assert sat_before.channel_metrics["github"].status == "satisfied"
    rewritten_for_hn = await rewrite_unsatisfied_queries(messy_idea, extracted_plan, sat_before.unsatisfied_channels, weak_rel)
    assert len(rewritten_for_hn.hacker_news_queries) >= 1

    # Simulate recovery on retry
    recovered_evidence = dict(weak_evidence)
    recovered_evidence["hacker_news"] = [{"title": "Automated contract review tools", "points": 50, "comments_count": 12, "url": "https://news.ycombinator.com/item?id=1"}]
    sat_after = evaluate_extraction_satisfaction(
        recovered_evidence,
        {"raw_counts": {"reddit": 0, "hacker_news": 5, "github": 1}},
        retried_channels=["hacker_news"],
        prior_unsatisfied=["hacker_news"],
    )
    assert "hacker_news" in sat_after.recovered_channels
    assert sat_after.overall_satisfaction_rate == 1.0
    print(f"[PASS] Checkpoint 2 (CRAG): detected unsatisfied HN (0/4 relevant), rewrote query, and verified recovery ({int(sat_after.overall_satisfaction_rate * 100)}% satisfied).")

    print("\n[SUCCESS] Query Extractor, Suitability Judge & CRAG Satisfaction tests passed!")


if __name__ == "__main__":
    asyncio.run(run_query_extractor_tests())
