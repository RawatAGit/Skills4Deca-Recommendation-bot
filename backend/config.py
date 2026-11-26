"""Environment configuration for the Skills4Deca backend.

All values are read from the environment (optionally via a local, gitignored
``.env`` file).  Importing this module never raises when optional keys are
missing so that health checks and the offline test-suite work without secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

COURSES_PATH = os.path.join(PROJECT_ROOT, "course_metadata_cache.json")
VISUALIZATION_PATH = os.path.join(PROJECT_ROOT, "visualization_data_precomputed.json")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20
MIN_RELEVANCE_SCORE = 0.70
MAX_RELATED_COURSES = 3

MAX_QUERY_CHARS = 500
MAX_CHAT_MESSAGES = 12  # most recent turns forwarded to the model
MAX_CHAT_MESSAGE_CHARS = 2000

RESPONSE_CACHE_SIZE = 256

LLM_TIMEOUT_SECONDS = 45.0
LLM_MAX_TOKENS = 1800
CHAT_MAX_TOKENS = 700


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings."""

    deepseek_api_key: Optional[str]
    deepseek_base_url: str
    deepseek_model: str
    port: int
    flask_env: str
    rate_limit_per_minute: int = 20
    disable_thinking: bool = False

    @property
    def deepseek_configured(self) -> bool:
        return bool(self.deepseek_api_key)


def _clean(value: Optional[str]) -> Optional[str]:
    value = (value or "").strip()
    return value or None


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def get_settings() -> Settings:
    """Read settings fresh from the current environment."""

    port = _int_env("PORT", 5000)

    base_url = _clean(os.getenv("DEEPSEEK_BASE_URL")) or DEFAULT_DEEPSEEK_BASE_URL
    raw_disable_thinking = _clean(os.getenv("LLM_DISABLE_THINKING"))
    if raw_disable_thinking is not None:
        disable_thinking = parse_bool(raw_disable_thinking, default=False)
    else:
        disable_thinking = "nebius" in base_url.lower()

    return Settings(
        deepseek_api_key=_clean(os.getenv("DEEPSEEK_API_KEY")),
        deepseek_base_url=base_url,
        deepseek_model=_clean(os.getenv("DEEPSEEK_MODEL")) or DEFAULT_DEEPSEEK_MODEL,
        port=port,
        flask_env=_clean(os.getenv("FLASK_ENV")) or "production",
        rate_limit_per_minute=max(0, _int_env("RATE_LIMIT_PER_MINUTE", 20)),
        disable_thinking=disable_thinking,
    )


def parse_bool(value: Any, default: bool = True) -> bool:
    """Parse booleans from JSON booleans, query strings, ints, or ``None``.

    This replaces the legacy ``value.lower()`` call that crashed whenever a
    ``POST`` body supplied a real JSON boolean.
    """

    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"1", "true", "yes", "on"}:
            return True
        if normalised in {"0", "false", "no", "off", ""}:
            return False
        return default
    return bool(value)


def clamp_top_k(value: Any, default: int = DEFAULT_TOP_K) -> int:
    """Coerce and clamp ``top_k`` to the supported range."""

    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(MIN_TOP_K, min(MAX_TOP_K, parsed))
