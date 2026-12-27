from fastapi import APIRouter
from datetime import datetime
from app.config import settings

router = APIRouter()

@router.get("/health", tags=["Health"])
async def health_check():
    """
    Service health and readiness probe.
    """
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "geminiConfigured": bool(settings.GEMINI_API_KEY),
        "geminiModel": settings.GEMINI_MODEL,
        "timestamp": datetime.utcnow().isoformat()
    }
