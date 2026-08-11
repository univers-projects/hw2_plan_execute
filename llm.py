"""Створення LLM-клієнта через OpenRouter OpenAI-сумісний API."""

from langchain_openai import ChatOpenAI

from config import get_settings

REQUEST_TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 2


def create_llm(*, model: str | None = None, temperature: float | None = None) -> ChatOpenAI:
    """Створити чат-модель за налаштуваннями з `.env`."""
    settings = get_settings()
    return ChatOpenAI(
        model=model or settings.model,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        temperature=settings.temperature if temperature is None else temperature,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )
