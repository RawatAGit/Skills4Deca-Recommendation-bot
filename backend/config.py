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

PIPELINE_MODES = ("cached_context", "agentic_tree")
DEFAULT_PIPELINE_MODE = "cached_context"

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

COURSES_PATH = os.path.join(PROJECT_ROOT, "course_metadata_cache.json")
TREE_PATH = os.path.join(PROJECT_ROOT, "course_tree.json")
VISUALIZATION_PATH = os.path.join(PROJECT_ROOT, "visualization_data_precomputed.json")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20
MIN_RELEVANCE_SCORE = 0.70

LLM_TIMEOUT_SECONDS = 45.0
LLM_MAX_TOKENS = 1800


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings."""

    deepseek_api_key: Optional[str]
    deepseek_base_url: str
    deepseek_model: str
    pipeline_mode: str
    port: int
    flask_env: str
    disable_thinking: bool = False

    @property
    def deepseek_configured(self) -> bool:
        return bool(self.deepseek_api_key)


def _clean(value: Optional[str]) -> Optional[str]:
    value = (value or "").strip()
    return value or None


def get_settings() -> Settings:
    """Read settings fresh from the current environment."""

    mode = _clean(os.getenv("PIPELINE_MODE")) or DEFAULT_PIPELINE_MODE
    try:
        mode = validate_mode(mode)
    except ValueError:
        # Never crash at import because of a bad deployment env var; requests
        # that explicitly pass an unknown mode are still rejected with 400.
        mode = DEFAULT_PIPELINE_MODE

    try:
        port = int(os.getenv("PORT", "5000"))
    except (TypeError, ValueError):
        port = 5000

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
        pipeline_mode=mode,
        port=port,
        flask_env=_clean(os.getenv("FLASK_ENV")) or "production",
        disable_thinking=disable_thinking,
    )


def validate_mode(mode: Any) -> str:
    """Return a normalised pipeline mode or raise ``ValueError``."""

    if mode is None:
        return DEFAULT_PIPELINE_MODE

    normalised = str(mode).strip().lower()
    if not normalised:
        return DEFAULT_PIPELINE_MODE
    if normalised not in PIPELINE_MODES:
        raise ValueError(
            f"Unknown pipeline mode '{mode}'. "
            f"Expected one of: {', '.join(PIPELINE_MODES)}."
        )
    return normalised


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
