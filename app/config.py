"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized runtime configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "RepoMind"
    app_version: str = "0.1.0"
    repomind_mode: Literal["api", "embedded"] = "api"
    repomind_api_url: str = "http://127.0.0.1:8000"
    repomind_cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Storage paths
    repomind_data_dir: Path = Field(default=Path("./data"))
    repomind_temp_dir: Path = Field(default=Path("./data/tmp_repos"))

    # Repository limits (tuned for 8 GB RAM local development)
    repomind_max_repo_size_mb: int = Field(default=50, ge=1, le=500)
    repomind_max_file_count: int = Field(default=2000, ge=10, le=20000)
    repomind_max_file_size_kb: int = Field(default=512, ge=16, le=5120)
    repomind_clone_timeout_seconds: int = Field(default=90, ge=10, le=300)
    repomind_cleanup_clones: bool = True

    # API hardening
    repomind_max_request_size_mb: int = Field(default=2, ge=1, le=20)
    repomind_rate_limit_per_minute: int = Field(default=60, ge=5, le=600)
    repomind_request_timeout_seconds: int = Field(default=60, ge=5, le=300)

    # Authentication & multi-tenancy
    auth_required: bool = True
    jwt_secret_key: SecretStr = Field(
        default_factory=lambda: SecretStr("repomind-dev-secret-change-in-production")
    )
    jwt_expire_minutes: int = Field(default=60, ge=5, le=10080)

    # Background job queue (optional Redis/RQ; falls back to in-process threads)
    redis_url: str | None = None

    # Scalable storage backends (zero-budget local defaults)
    db_backend: Literal["sqlite", "postgres"] = "sqlite"
    vector_backend: Literal["faiss", "pgvector"] = "faiss"
    storage_backend: Literal["local", "s3"] = "local"
    postgres_dsn: SecretStr | None = None
    s3_bucket: str | None = None
    s3_endpoint_url: str | None = None

    # External APIs (optional)
    github_token: SecretStr | None = None
    github_api_base_url: str = "https://api.github.com"

    # LLM configuration
    llm_provider: Literal["ollama", "openrouter"] = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5-coder:3b"
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "meta-llama/llama-3.2-3b-instruct:free"
    llm_timeout_seconds: int = Field(default=120, ge=10, le=300)

    # Local embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=16, ge=1, le=128)

    @field_validator("repomind_data_dir", "repomind_temp_dir", mode="after")
    @classmethod
    def _normalize_path(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins, rejecting blank entries."""
        return [
            origin.strip() for origin in self.repomind_cors_origins.split(",") if origin.strip()
        ]

    @property
    def sqlite_db_path(self) -> Path:
        """Path to the local SQLite metadata database."""
        return self.repomind_data_dir / "repomind.db"

    @property
    def faiss_dir(self) -> Path:
        """Directory storing per-repository FAISS indexes."""
        return self.repomind_data_dir / "faiss_indexes"

    @property
    def max_repo_size_bytes(self) -> int:
        return self.repomind_max_repo_size_mb * 1024 * 1024

    @property
    def max_file_size_bytes(self) -> int:
        return self.repomind_max_file_size_kb * 1024

    @property
    def max_request_size_bytes(self) -> int:
        return self.repomind_max_request_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required local storage directories safely."""
        self.repomind_data_dir.mkdir(parents=True, exist_ok=True)
        self.repomind_temp_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
