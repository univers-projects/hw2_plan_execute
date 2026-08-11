
"""Конфігурація HW2: LLM, persistence та локальні артефакти.

Значення читаються з `.env`, щоб ключі провайдера не потрапляли в код.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINT_DB_PATH = PROJECT_ROOT / "agent_state.db"
CHROMA_DB_PATH = PROJECT_ROOT / "chroma_db"


class Settings(BaseSettings):
    """Налаштування застосунку з `.env` або змінних оточення."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: SecretStr = Field(description="Ключ доступу до OpenRouter")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        description="Базовий URL OpenAI-сумісного API OpenRouter",
    )
    model: str = Field(
        default="openai/gpt-5.6-luna",
        description="Ідентифікатор моделі в OpenRouter",
    )
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    planner_model: str | None = Field(
        default=None,
        description="Окрема модель для planner; якщо None, використовується MODEL",
    )
    executor_model: str | None = Field(
        default=None,
        description="Окрема модель для executor; якщо None, використовується MODEL",
    )
    replanner_model: str | None = Field(
        default=None,
        description="Окрема модель для replanner; якщо None, використовується MODEL",
    )
    planner_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    executor_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    replanner_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_plan_steps: int = Field(
        default=6,
        ge=1,
        le=12,
        description="Максимальна кількість кроків у плані",
    )
    recursion_limit: int = Field(
        default=30,
        ge=5,
        description="Ліміт вузлів LangGraph на один запуск",
    )
    max_replans: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Скільки разів replanner може змінювати план за один запуск",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Повернути кешований екземпляр налаштувань."""
    return Settings()  # type: ignore[call-arg]
