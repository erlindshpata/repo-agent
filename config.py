"""Centralized configuration for RepoAgent.

All settings are overridable via environment variables (prefixed with
``REPOAGENT_``) or a local ``.env`` file. Sensible defaults let the system run
out of the box once Docker Desktop and Ollama are up.

Example overrides::

    REPOAGENT_OLLAMA_MODEL=llama3.1:8b
    REPOAGENT_MAX_RETRIES=5
"""
from __future__ import annotations

import os

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path to the project root (directory containing this file), so
# relative defaults resolve the same way no matter where the process is
# launched from.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


class Settings(BaseSettings):
    """Runtime configuration, populated from env vars / ``.env``."""

    # --- LLM provider selection ------------------------------------------
    # Which backend the Planner/Coder use: "ollama" (local, no API key) or
    # "gemini" (Google, needs an API key). Switch via REPOAGENT_LLM_PROVIDER.
    llm_provider: str = "ollama"
    # Deterministic-ish generation for reproducible code edits (both providers).
    llm_temperature: float = 0.1

    # --- Ollama (local open-source models) -------------------------------
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b"

    # --- Google Gemini ---------------------------------------------------
    gemini_model: str = "gemini-2.0-flash"
    # Honors either REPOAGENT_GOOGLE_API_KEY or a plain GOOGLE_API_KEY, so an
    # existing Google key in your environment works without renaming it.
    google_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("REPOAGENT_GOOGLE_API_KEY", "GOOGLE_API_KEY"),
    )

    # --- Retrieval (ChromaDB) --------------------------------------------
    chroma_persist_dir: str = os.path.join(PROJECT_ROOT, ".chroma_db")
    chroma_collection_name: str = "repo_agent_codebase"
    retrieval_top_k: int = 5

    # --- Codebase under maintenance --------------------------------------
    test_bed_dir: str = os.path.join(PROJECT_ROOT, "test_bed")

    # --- Docker sandbox ---------------------------------------------------
    # Image with pytest baked in; build once via:
    #   docker build -t repo-agent-sandbox -f sandbox.Dockerfile .
    sandbox_docker_image: str = "repo-agent-sandbox"
    sandbox_timeout_s: int = 120
    sandbox_mem_limit: str = "256m"

    # --- Agent loop -------------------------------------------------------
    max_retries: int = 3
    # How many times to re-ask the LLM when its output can't be parsed.
    parse_retry_count: int = 2

    # --- Logging ----------------------------------------------------------
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="REPOAGENT_",
        extra="ignore",
    )


# Import this singleton everywhere: ``from config import settings``.
settings = Settings()
