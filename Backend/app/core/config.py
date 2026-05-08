"""
core/config.py
==============
Loads all environment variables from .env using pydantic-settings.
Import `settings` anywhere in the app instead of calling os.getenv directly.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── PostgreSQL (Neon) ─────────────────────────────────────────────────
    # Must be set. Format: postgresql://user:pass@host/db?sslmode=require&...
    # The postgres.py module will strip any asyncpg-incompatible params.
    DATABASE_URL: str

    # ── Qdrant Cloud ──────────────────────────────────────────────────────
    # Optional here so the app starts for auth-only testing without Qdrant.
    # Module 3 (retriever.py) will raise a clear error if these are missing.
    QDRANT_CLUSTER_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None

    # ── Embedding model ───────────────────────────────────────────────────
    EMBED_MODEL_NAME: str = "nomic-ai/nomic-embed-text-v1.5"
    DENSE_DIM: int = 768

    # ── Ollama (local LLM) ────────────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5"

    # ── JWT Auth ──────────────────────────────────────────────────────────
    SECRET_KEY: str           # generate with: openssl rand -hex 32
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # ── App ───────────────────────────────────────────────────────────────
    ENVIRONMENT: str = "development"
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


# Single shared instance — import this everywhere
settings = Settings()