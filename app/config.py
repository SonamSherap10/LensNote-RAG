from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM model IDs
    primary_model: str = "gemini-3.5-flash-lite"
    fallback_model: str = "openai/gpt-oss-120b"

    # Embedding model and output size
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768

    # Application settings
    app_env: Literal["development", "testing", "production"] = "development"
    client_url: str = "http://localhost:5173"
    log_level: str = "INFO"
    rate_limit: str = "10/minute"
    cache_expiration: int = 3600
    max_retries: int = 3

    # Required database setting
    supabase_url: SecretStr
    supabase_project_url: str
    supabase_service_role_key: SecretStr

    # Credentials / optional integrations
    gemini_api_key: SecretStr
    groq_api_key: SecretStr
    # supabase_service_role_key: SecretStr

    sentry_dsn: SecretStr | None = None
    redis_url: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()