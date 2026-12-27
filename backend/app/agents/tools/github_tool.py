from typing import List, Dict, Any
import httpx
from langchain_core.tools import tool
from app.config import settings

@tool
async def audit_github_tech_stack(tech_query: str) -> List[Dict[str, Any]]:
    """
    Search GitHub repositories to evaluate open-source software libraries, community adoption, and technical feasibility.
    
    Args:
        tech_query: The technical architecture, language, or domain framework to search.
    """
    headers = {
        "User-Agent": "Evifacto-TechAuditor/2.0",
        "Accept": "application/vnd.github.v3+json"
    }
    if settings.GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {settings.GITHUB_TOKEN}"

    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            resp = await client.get(
                "https://api.github.com/search/repositories",
                params={"q": tech_query, "sort": "stars", "order": "desc", "per_page": 4},
                headers=headers,
            )
            if resp.status_code == 200:
                data = resp.json()
                items = data.get("items", [])
                return [
                    {
                        "repo_name": item.get("full_name", ""),
                        "stars": item.get("stargazers_count", 0),
                        "language": item.get("language") or "Python/TypeScript",
                        "description": (item.get("description") or "")[:180],
                        "url": item.get("html_url", "")
                    }
                    for item in items
                ]
    except Exception:
        pass

    return []
