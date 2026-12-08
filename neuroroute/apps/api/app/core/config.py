"""Application configuration loaded from environment variables."""
from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    APP_NAME: str = "NeuroRoute"
    APP_ENV: str = "development"
    APP_DEBUG: bool = False
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    # Database
    DATABASE_URL: str = "sqlite:///./neuroroute_data/neuroroute.db"

    # Cache / Rate limiting
    REDIS_URL: str = "memory://"

    # Security
    JWT_SECRET_KEY: str = Field(
        default="dev-only-insecure-secret-change-in-production-64chars-00000000"
    )
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    CREDENTIALS_MASTER_KEY: str = Field(
        default="dev-only-master-key-change-in-production"
    )
    CORS_ALLOWED_ORIGINS: str = (
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000"
    )

    # Limits
    DEFAULT_RATE_LIMIT_PER_MINUTE: int = 60
    MAX_REQUEST_BODY_BYTES: int = 1048576

    # Provider credentials (optional in local/mocked mode)
    OPENAI_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    HUGGINGFACE_API_KEY: str = ""

    # Observability
    PROMETHEUS_ENABLED: bool = True
    OTEL_EXPORTER_OTLP_ENDPOINT: str = ""

    class Config:
        env_file = ".env"
        case_sensitive = True

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.CORS_ALLOWED_ORIGINS.split(",") if o.strip()]

    @property
    def sqlite_path(self) -> str:
        if self.DATABASE_URL.startswith("sqlite:///"):
            raw = self.DATABASE_URL[len("sqlite:///"):]
            if raw == ":memory:":
                return raw
            p = Path(raw)
            p.parent.mkdir(parents=True, exist_ok=True)
            return str(p)
        return "./neuroroute_data/neuroroute.db"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
