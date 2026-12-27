import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load configuration from the repository root, regardless of where Uvicorn is launched.
load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")

class Settings(BaseSettings):
    PROJECT_NAME: str = "Evifacto AI - Venture Intelligence Engine"
    VERSION: str = "2.0.0"
    API_V1_STR: str = "/api/v1"
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
    SERPER_API_KEY: str = os.getenv("SERPER_API_KEY", "")
    GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
    PORT: int = int(os.getenv("PORT", 8000))
    HOST: str = "0.0.0.0"
    REPORTS_FILE_PATH: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports.json")

    class Config:
        case_sensitive = True

settings = Settings()
