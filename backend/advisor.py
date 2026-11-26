"""Single-call cached long-context course advisor.

The full catalog lives in an immutable prompt prefix that is shared by both
tasks (recommendation and follow-up chat), so DeepSeek's automatic prefix
cache reuses it across every request.  Per-request values (query, ``top_k``,
search context) only appear after that prefix.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

from backend.catalog import Catalog
from backend.config import (
    CHAT_MAX_TOKENS,
    DEFAULT_TOP_K,
    LLM_MAX_TOKENS,
    MAX_CHAT_MESSAGE_CHARS,
    MAX_CHAT_MESSAGES,
    MAX_RELATED_COURSES,
    RESPONSE_CACHE_SIZE,
)
from backend.llm_client import call_structured, call_text, get_default_llm
from backend.schemas import RecommendationLLMResponse, hydrate_recommendations

# ============================================================================
# Prompts
# ============================================================================

_PREAMBLE = """You are the course advisor for Skills4Deca, a Baltic construction and built-environment education platform covering Tallinn University of Technology (TalTech), VilniusTech, and Riga Technical University (RTU).

Below is the complete course catalog. Each course has a short reference such as [C01]."""

_RECOMMEND_SCHEMA_JSON = """{
  "recommended": [
    {
      "course_ref": "C01",
      "relevance_score": 0.92,
      "matched_concepts": ["Concept 1", "Concept 2"],
      "reason": "1-2 sentences on how this course serves the user's goal, citing specific topics it covers."
    }
  ],
  "related": [
    {
      "course_ref": "C07",
      "reason": "One sentence on why this adjacent course is worth a look."
    }
  ]
}"""

_RECOMMEND_TASK = f"""TASK: RECOMMEND COURSES

"recommended" rules:
- Select ONLY courses that DIRECTLY match the user's requested topic, technology, or domain.
- Do NOT add loosely related or foundational courses to fill the requested maximum.
- Only select courses with relevance_score >= 0.70, sorted descending, at most the requested number.

"related" rules:
- Up to {MAX_RELATED_COURSES} courses NOT in "recommended" that a learner with this goal would also benefit from: a neighbouring topic, a useful foundation, or a natural next step.
- Leave "related" empty when "recommended" is empty.

General rules:
- If the query is unrelated to construction, the built environment, buildings, housing, civil engineering, energy systems, sustainability, materials, digital construction, or AEC economics/management, return empty lists.
- Cite only facts present in the course description or topics. Never invent topics, tools, or technologies.
- Use course references exactly as provided (for example C01). Never invent references.

You MUST respond with a single valid JSON object (no markdown fences, no commentary) using exactly this schema:
{_RECOMMEND_SCHEMA_JSON}"""

_CHAT_TASK = """TASK: FOLLOW-UP CHAT

The user has already received course recommendations and is asking follow-up questions.
- Answer using only facts from the catalog above: course content, topics, university, and coordinator. Compare courses, suggest an order to take them, or point to other catalog courses when helpful.
- The catalog has no information on dates, fees, ECTS credits, language, or enrolment. If asked, say so and suggest contacting the university.
- If the question is unrelated to the courses or the user's learning goals, briefly say you can only help with Skills4Deca courses.
- Refer to courses by their exact title and university. Never show the bracketed references such as [C01].
- Be concise: at most about 150 words. Use plain text; lines starting with "- " are allowed for short lists. No headings, tables, or markdown emphasis."""

_PREFIX_ATTR = "_advisor_prompt_prefix"


def get_prompt_prefix(catalog: Catalog) -> str:
    """Byte-identical, cache-critical prefix shared by every request."""

    prefix = getattr(catalog, _PREFIX_ATTR, None)
    if prefix is None:
        prefix = (
            _PREAMBLE
            + "\n\nCOURSE CATALOG:\n\n"
            + catalog.canonical_catalog_text()
            + "\n\n"
        )
        setattr(catalog, _PREFIX_ATTR, prefix)
    return prefix


def build_recommend_system_prompt(catalog: Catalog) -> str:
    return get_prompt_prefix(catalog) + _RECOMMEND_TASK


def build_recommend_user_prompt(query: str, top_k: int) -> str:
    return (
        f'User Query: "{query}"\n'
        f"Max recommended courses: {top_k}\n\n"
        "Return valid JSON matching the required schema."
    )


def _format_refs(catalog: Catalog, course_ids: Sequence[str]) -> str:
    lines = []
    for course_id in course_ids:
        ref = catalog.id_to_ref.get(course_id)
        if ref is None:
            continue
        record = catalog.ref_to_course[ref]
        lines.append(f"- [{ref}] {record.course_title} ({record.university_short})")
    return "\n".join(lines) or "- (none)"


def build_chat_system_prompt(
    catalog: Catalog,
    query: str,
    recommended_ids: Sequence[str],
    related_ids: Sequence[str],
) -> str:
    context = (
        "\n\nSEARCH CONTEXT\n"
        f'The user searched for: "{query}"\n'
        f"Courses recommended to them:\n{_format_refs(catalog, recommended_ids)}\n"
        f"Related courses suggested:\n{_format_refs(catalog, related_ids)}"
    )
    return get_prompt_prefix(catalog) + _CHAT_TASK + context


# ============================================================================
# LLM injection (tests) and response cache
# ============================================================================

_llm_override: Optional[Any] = None


def set_llm_override(llm: Optional[Any]) -> None:
    """Inject a fake/stub LLM (used by the offline test-suite)."""

    global _llm_override
    _llm_override = llm


def _resolve_llm(llm: Optional[Any]) -> Any:
    return llm or _llm_override or get_default_llm()


class _ResponseCache:
    """Small thread-safe LRU for repeated identical searches."""

    def __init__(self, size: int):
        self.size = size
        self._items: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Optional[Dict[str, Any]]:
        with self._lock:
            value = self._items.get(key)
            if value is None:
                return None
            self._items.move_to_end(key)
            return copy.deepcopy(value)

    def put(self, key: tuple, value: Dict[str, Any]) -> None:
        with self._lock:
            self._items[key] = copy.deepcopy(value)
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_cache = _ResponseCache(RESPONSE_CACHE_SIZE)


def clear_response_cache() -> None:
    _cache.clear()


def _cache_key(query: str, top_k: int) -> tuple:
    return (" ".join(query.lower().split()), top_k)


# ============================================================================
# Public API
# ============================================================================


def recommend(
    catalog: Catalog,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    llm: Optional[Any] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Recommend courses for ``query`` with one cached-context LLM call."""

    start = time.perf_counter()
    key = _cache_key(query, top_k)
    if use_cache:
        cached = _cache.get(key)
        if cached is not None:
            cached["query"] = query
            cached["cached"] = True
            cached["processing_time_s"] = round(time.perf_counter() - start, 4)
            return cached

    response, usage = call_structured(
        llm=_resolve_llm(llm),
        system_prompt=build_recommend_system_prompt(catalog),
        user_prompt=build_recommend_user_prompt(query, top_k),
        schema=RecommendationLLMResponse,
        temperature=0.1,
        max_tokens=LLM_MAX_TOKENS,
    )
    recommendations, related = hydrate_recommendations(catalog, response, top_k)

    result = {
        "query": query,
        "recommendations": recommendations,
        "related_courses": related,
        "total_results": len(recommendations),
        "cached": False,
        "processing_time_s": round(time.perf_counter() - start, 4),
        "usage": usage.to_dict(),
    }
    if use_cache:
        _cache.put(key, result)
    return result


def normalise_chat_messages(raw: Any) -> List[Dict[str, str]]:
    """Validate client-supplied chat history; raise ``ValueError`` if unusable.

    Keeps the most recent turns, trims long messages, and guarantees the
    history starts and ends with a user message.
    """

    if not isinstance(raw, list):
        raise ValueError("messages must be a list.")

    messages: List[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        messages.append({"role": role, "content": content[:MAX_CHAT_MESSAGE_CHARS]})

    messages = messages[-MAX_CHAT_MESSAGES:]
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("The last message must be a non-empty user message.")
    return messages


def chat(
    catalog: Catalog,
    messages: List[Dict[str, str]],
    query: str = "",
    recommended_ids: Sequence[str] = (),
    related_ids: Sequence[str] = (),
    llm: Optional[Any] = None,
) -> Dict[str, Any]:
    """Answer a follow-up question about the catalog and prior results."""

    start = time.perf_counter()
    system_prompt = build_chat_system_prompt(
        catalog, query, recommended_ids, related_ids
    )
    reply, usage = call_text(
        llm=_resolve_llm(llm),
        messages=[{"role": "system", "content": system_prompt}, *messages],
        temperature=0.3,
        max_tokens=CHAT_MAX_TOKENS,
    )
    return {
        "reply": reply,
        "processing_time_s": round(time.perf_counter() - start, 4),
        "usage": usage.to_dict(),
    }
