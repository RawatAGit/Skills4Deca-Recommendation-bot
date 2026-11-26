"""Shared fixtures for the offline Skills4Deca test-suite.

No network calls and no DEEPSEEK_API_KEY are required: the advisor receives a
deterministic fake LLM via ``backend.advisor.set_llm_override``.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Rate limiting would make the contract tests order-dependent.
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"

from backend import advisor  # noqa: E402
from backend.catalog import Catalog  # noqa: E402
from backend.config import COURSES_PATH  # noqa: E402
from backend.llm_client import LLMResult, UsageInfo  # noqa: E402


class FakeLLM:
    """Deterministic stand-in for ``DeepSeekLLM``."""

    def __init__(self, responses: List[Any]):
        self.responses = list(responses)
        self.calls: List[Dict[str, Any]] = []
        self.usage = UsageInfo(
            prompt_tokens=1000,
            completion_tokens=50,
            prompt_cache_hit_tokens=900,
            prompt_cache_miss_tokens=100,
        )

    def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1800,
        json_mode: bool = True,
    ) -> LLMResult:
        self.calls.append(
            {
                "messages": messages,
                "system_prompt": messages[0]["content"],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
            }
        )
        if not self.responses:
            raise AssertionError("FakeLLM received more calls than expected")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, str):
            content = response
        else:
            content = json.dumps(response)
        return LLMResult(content=content, usage=self.usage)


def recommend_response(
    ref: str = "C01",
    score: float = 0.9,
    related: List[str] | None = None,
) -> Dict[str, Any]:
    return {
        "recommended": [
            {
                "course_ref": ref,
                "relevance_score": score,
                "matched_concepts": ["concept one", "concept two"],
                "reason": "Directly covers the requested topic.",
            }
        ],
        "related": [
            {"course_ref": item, "reason": "Adjacent topic."}
            for item in (related or [])
        ],
    }


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog.load(COURSES_PATH)


@pytest.fixture()
def fake_llm_factory():
    return FakeLLM


@pytest.fixture(autouse=True)
def _isolate_advisor():
    advisor.clear_response_cache()
    yield
    advisor.set_llm_override(None)
    advisor.clear_response_cache()
