import re
from typing import List, Dict, Any, Optional
import httpx
from langchain_core.tools import tool
from app.config import settings


def _extract_subreddit_from_url(url: str) -> str:
    match = re.search(r"reddit\.com/r/([^/]+)", url or "", flags=re.IGNORECASE)
    return f"r/{match.group(1)}" if match else "r/reddit"


@tool
async def search_reddit_pain_points(keyword: str, subreddits: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """
    Search Reddit communities for genuine customer pain points and complaints.
    Uses Tavily or Serper (`site:reddit.com`) when configured, otherwise attempts
    Reddit public JSON search and returns [] honestly if blocked or empty.

    Args:
        keyword: The problem, product concept, or target market to search for.
        subreddits: Optional list of subreddits to prioritize.
    """
    clean_subs = [s.lstrip("r/").strip() for s in (subreddits or ["SaaS", "startups"]) if s.strip()]
    results: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=8.0) as client:
        # 1. Preferred production path: Tavily Search API scoped to reddit.com
        if settings.TAVILY_API_KEY:
            try:
                resp = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": settings.TAVILY_API_KEY,
                        "query": keyword,
                        "include_domains": ["reddit.com"],
                        "max_results": 5,
                    },
                )
                if resp.status_code == 200:
                    for item in resp.json().get("results", []):
                        url = item.get("url", "")
                        results.append({
                            "source": _extract_subreddit_from_url(url),
                            "title": item.get("title", ""),
                            "snippet": (item.get("content", "") or "")[:280],
                            "upvotes": 0,
                            "comments": 0,
                            "url": url,
                        })
                    if results:
                        return results
            except Exception:
                pass

        # 2. Alternative production path: Serper Google SERP API (`site:reddit.com`)
        if settings.SERPER_API_KEY:
            try:
                sub_filter = " OR ".join(f"site:reddit.com/r/{s}" for s in clean_subs[:3])
                serper_query = f"({sub_filter}) {keyword}" if clean_subs else f"site:reddit.com {keyword}"
                resp = await client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": settings.SERPER_API_KEY, "Content-Type": "application/json"},
                    json={"q": serper_query, "num": 5},
                )
                if resp.status_code == 200:
                    for item in resp.json().get("organic", []):
                        url = item.get("link", "")
                        results.append({
                            "source": _extract_subreddit_from_url(url),
                            "title": item.get("title", ""),
                            "snippet": (item.get("snippet", "") or "")[:280],
                            "upvotes": 0,
                            "comments": 0,
                            "url": url,
                        })
                    if results:
                        return results
            except Exception:
                pass

        # 3. Direct Reddit JSON search fallback (may return 403 from datacenter/blocked IPs)
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EvifactoAgent/2.0"}
        for sub in clean_subs[:3]:
            try:
                resp = await client.get(
                    f"https://www.reddit.com/r/{sub}/search.json",
                    params={"q": keyword, "restrict_sr": 1, "sort": "relevance", "limit": 3},
                    headers=headers,
                    timeout=3.0,
                )
                if resp.status_code == 200:
                    children = resp.json().get("data", {}).get("children", [])
                    for post in children:
                        pdata = post.get("data", {})
                        results.append({
                            "source": f"r/{sub}",
                            "title": pdata.get("title", ""),
                            "snippet": (pdata.get("selftext", "") or pdata.get("title", ""))[:280],
                            "upvotes": pdata.get("score", 0),
                            "comments": pdata.get("num_comments", 0),
                            "url": f"https://reddit.com{pdata.get('permalink', '')}",
                        })
                elif resp.status_code in (403, 429):
                    break
            except Exception:
                continue

    return results
