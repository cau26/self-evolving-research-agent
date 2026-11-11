"""Centralized application settings.

Loads configuration from environment variables (and an optional ``.env`` file)
using ``pydantic-settings``. All other modules should import the shared
:data:`settings` instance instead of reading ``os.environ`` directly, so that
configuration is validated and typed in exactly one place.

Phase 1 note: these settings are intentionally minimal. LLM credentials are
declared for forward compatibility but are NOT used to make API calls yet.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- LLM provider (reserved for future integration) --------------------
    llm_provider: str = Field(default="openai", description="LLM provider name.")
    llm_api_key: str = Field(default="", description="LLM API key (unused in Phase 1).")
    llm_model: str = Field(default="gpt-4o-mini", description="Default model id.")
    llm_base_url: str = Field(default="", description="Optional custom API base URL.")

    # -- Storage -----------------------------------------------------------
    database_url: str = Field(
        default="sqlite:///outputs/ai_scientist.db",
        description="Database connection string.",
    )

    # -- Research loop -----------------------------------------------------
    max_iterations: int = Field(default=5, ge=1, description="Max research iterations.")
    output_dir: str = Field(default="outputs", description="Directory for artifacts.")

    # -- Application -------------------------------------------------------
    log_level: str = Field(default="INFO", description="Root logging level.")


# Shared, import-once settings instance.
settings = Settings()
