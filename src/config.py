"""Application settings, read from environment variables and the .env file."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_PORT = 7860  # Gradio's usual port


@dataclass(frozen=True)
class Settings:
    """Validated application settings."""

    # repr=False keeps the key out of logs and tracebacks that print Settings.
    api_key: str = field(repr=False)
    model_name: str
    temperature: float
    api_base_url: str | None  # None means the provider's default
    port: int
    database_url: str | None  # None means in-memory snapshots and memory


def _read(*names: str) -> str | None:
    """Return the first of these variables that is set and not blank."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return None


def load_settings(env_file: Path = ENV_FILE) -> Settings:
    """Load settings. Real environment variables take priority over `env_file`.

    Raises ValueError if a required setting is missing or a value is invalid.
    """
    load_dotenv(env_file, override=False)

    api_key = _read("OPENAI_API_KEY", "OPEN_API_KEY")
    model_name = _read("LLM_MODEL")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY in the environment or .env")
    if not model_name:
        raise ValueError("Set LLM_MODEL in the environment or .env")

    raw_temperature = _read("TEMPERATURE", "temperature")
    try:
        temperature = float(raw_temperature or DEFAULT_TEMPERATURE)
    except ValueError:
        raise ValueError(f"TEMPERATURE must be a number: {raw_temperature!r}") from None
    if not 0 <= temperature <= 2:
        raise ValueError(f"TEMPERATURE must be between 0 and 2: {temperature}")

    raw_port = _read("PORT")
    try:
        port = int(raw_port or DEFAULT_PORT)
    except ValueError:
        raise ValueError(f"PORT must be a whole number: {raw_port!r}") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"PORT must be between 1 and 65535: {port}")


    return Settings(
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        api_base_url=_read("OPENAI_BASE_URL"),
        port=port,
        database_url=_read("DATABASE_URL"),
    )

settings = load_settings()

llm = ChatOpenAI(
    model=settings.model_name,
    api_key=settings.api_key
)