"""LLM provider factory.

Builds the chat model for the configured provider so the agent nodes stay
provider-agnostic. Selected by ``settings.llm_provider``:

* ``"ollama"`` — a local open-source model via Ollama (no API key).
* ``"gemini"`` — Google Gemini (needs ``GOOGLE_API_KEY``).

Both return a LangChain ``BaseChatModel``, and both are driven the same way:
the Planner/Coder use strict fenced-block prompting + tolerant parsing (see
``src/utils/parsing.py``), which works regardless of provider.

Provider SDKs are imported lazily inside each builder, so you only need the
package for the provider you actually use.
"""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_llm() -> BaseChatModel:
    """Return a chat model for the configured provider."""
    provider = settings.llm_provider.strip().lower()
    if provider == "ollama":
        return _build_ollama()
    if provider == "gemini":
        return _build_gemini()
    raise ValueError(
        f"Unknown llm_provider '{settings.llm_provider}'. "
        "Set REPOAGENT_LLM_PROVIDER to 'ollama' or 'gemini'."
    )


def _build_ollama() -> BaseChatModel:
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "langchain-ollama is not installed. Run: pip install langchain-ollama"
        ) from exc

    logger.info("Using Ollama model '%s' at %s", settings.ollama_model, settings.ollama_base_url)
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
    )


def _build_gemini() -> BaseChatModel:
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "langchain-google-genai is not installed. "
            "Run: pip install langchain-google-genai"
        ) from exc

    if not settings.google_api_key:
        raise ValueError(
            "llm_provider='gemini' but no API key found. Set GOOGLE_API_KEY "
            "(or REPOAGENT_GOOGLE_API_KEY) in your .env. Get one at "
            "https://aistudio.google.com/apikey"
        )

    logger.info("Using Gemini model '%s'", settings.gemini_model)
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=settings.llm_temperature,
    )
