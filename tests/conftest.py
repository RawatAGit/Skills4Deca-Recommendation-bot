"""Shared fixtures for the offline Skills4Deca test-suite.

No network calls and no DEEPSEEK_API_KEY are required: the pipelines receive a
deterministic fake LLM via ``backend.pipelines.set_llm_override``.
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

# Keep the contract tests deterministic regardless of the developer's shell.
os.environ.setdefault("PIPELINE_MODE", "cached_context")

from backend.catalog import Catalog, load_course_tree  # noqa: E402
from backend.config import COURSES_PATH, TREE_PATH  # noqa: E402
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

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1800,
    ) -> LLMResult:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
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


def selection_response(
    ref: str = "C01",
    score: float = 0.9,
    explanation: str = "This course matches your goal.",
) -> Dict[str, Any]:
    return {
        "selected_courses": [
            {
                "course_ref": ref,
                "relevance_score": score,
                "matched_concepts": ["concept one", "concept two"],
                "selection_reason": "Directly covers the requested topic.",
                "explanation": explanation,
            }
        ]
    }


def scout_response(
    in_domain: bool = True,
    refs: List[str] | None = None,
) -> Dict[str, Any]:
    return {
        "in_domain": in_domain,
        "selected_branches": ["bim_digital_twins"] if in_domain else [],
        "candidate_refs": list(refs or []),
        "scout_reasoning": "Test scout reasoning.",
    }


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog.load(COURSES_PATH)


@pytest.fixture(scope="session")
def course_tree() -> Dict[str, Any]:
    tree = load_course_tree(TREE_PATH)
    assert tree is not None, "course_tree.json is missing"
    return tree


@pytest.fixture()
def fake_llm_factory():
    return FakeLLM
