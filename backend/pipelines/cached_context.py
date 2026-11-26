"""Option 1: single-call cached long-context ("zero-RAG") pipeline.

The full 49-course catalog lives in an immutable ``system`` prompt prefix so
DeepSeek's automatic prefix cache can reuse it across requests.  Per-query
values (query text, ``top_k``, explanation flag) appear only in the ``user``
message.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

from backend.catalog import Catalog
from backend.llm_client import call_structured
from backend.schemas import CourseSelectionLLMResponse, hydrate_selected_courses

SEARCH_METHOD = "Single-Call Cached Long-Context (DeepSeek)"

_SELECTION_SCHEMA_JSON = """{
  "selected_courses": [
    {
      "course_ref": "C01",
      "relevance_score": 0.92,
      "matched_concepts": ["Concept 1", "Concept 2"],
      "selection_reason": "1-2 sentences citing specific matching topics or content from this course.",
      "explanation": "2-3 personalized sentences explaining how this course helps the user's specific goal."
    }
  ]
}"""

_STATIC_PROMPT_ATTR = "_cached_context_static_prompt"


def build_advisor_system_prompt() -> str:
    """Static expert-advisor rules + JSON schema (no catalog, no query)."""

    return f"""You are an expert course advisor for Skills4Deca, a Baltic construction and built-environment education platform covering Tallinn University of Technology (TalTech), VilniusTech, and Riga Technical University (RTU).

STRICT SELECTION RULES:
- Select ONLY courses that DIRECTLY match the user's requested topic, technology, or domain.
- Do NOT return loosely related or tangential courses to fill the requested maximum.
- Do NOT return foundational or prerequisite courses unless the user explicitly asks for fundamentals or an overview.
- If the query is unrelated to construction, the built environment, buildings, housing, civil engineering, energy systems, sustainability, materials, digital construction, or AEC economics/management, return an empty list.
- If no course directly matches, return {{"selected_courses": []}}. This is preferred over irrelevant results.
- Only select courses with relevance_score >= 0.70.
- Return at most the requested number of courses, sorted descending by relevance_score.
- Cite only facts present in the provided course description or topics. Never invent topics, tools, or technologies that are not listed for that course.
- Use the short course reference exactly as provided (for example C01). Never invent references.

You MUST respond with a single valid JSON object (no markdown fences, no commentary) using exactly this schema:
{_SELECTION_SCHEMA_JSON}"""


def build_cached_system_prompt(catalog: Catalog) -> str:
    """Immutable ``system`` prompt: static rules + full catalog."""

    return (
        build_advisor_system_prompt()
        + "\n\nFULL COURSE CATALOG (all courses, complete descriptions):\n\n"
        + catalog.canonical_catalog_text()
    )


def get_cached_system_prompt(catalog: Catalog) -> str:
    """Return the cached, byte-identical system prompt for this catalog."""

    prompt = getattr(catalog, _STATIC_PROMPT_ATTR, None)
    if prompt is None:
        prompt = build_cached_system_prompt(catalog)
        setattr(catalog, _STATIC_PROMPT_ATTR, prompt)
    return prompt


def build_user_prompt(query: str, top_k: int, use_explanation: bool) -> str:
    return (
        f'User Query: "{query}"\n'
        f"Max Courses (top_k): {top_k}\n"
        f"Include Explanation: {str(bool(use_explanation)).lower()}\n\n"
        "Return valid JSON matching the required schema. If Include Explanation "
        'is false, set "explanation" to an empty string.'
    )


def _emit(
    on_event: Optional[Callable[[Dict[str, Any]], None]],
    step_id: int,
    step_name: str,
    status: str,
    **extra: Any,
) -> None:
    if on_event is None:
        return
    payload: Dict[str, Any] = {
        "type": "progress",
        "step_id": step_id,
        "step_name": step_name,
        "status": status,
    }
    payload.update({key: value for key, value in extra.items() if value is not None})
    on_event(payload)


def run_cached_context(
    catalog: Catalog,
    query: str,
    top_k: int = 5,
    use_explanation: bool = True,
    llm: Any = None,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute the single-call cached-context pipeline."""

    start = time.perf_counter()

    _emit(
        on_event,
        0,
        "catalog_context",
        "starting",
        message=f"Loading {len(catalog.records)}-course catalog prefix context...",
    )
    context_start = time.perf_counter()
    system_prompt = get_cached_system_prompt(catalog)
    user_prompt = build_user_prompt(query, top_k, use_explanation)
    context_time = time.perf_counter() - context_start
    _emit(
        on_event,
        0,
        "catalog_context",
        "completed",
        time_taken=context_time,
    )

    _emit(
        on_event,
        1,
        "deep_matching",
        "starting",
        message=f"Matching all {len(catalog.records)} courses with DeepSeek cached context...",
    )
    llm_start = time.perf_counter()
    response, usage = call_structured(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=CourseSelectionLLMResponse,
        temperature=0.1,
        max_tokens=1800,
    )
    llm_time = time.perf_counter() - llm_start
    _emit(on_event, 1, "deep_matching", "completed", time_taken=llm_time)

    _emit(
        on_event,
        2,
        "validation",
        "starting",
        message="Validating schema, relevance threshold, and explanations...",
    )
    validation_start = time.perf_counter()
    recommendations = hydrate_selected_courses(
        catalog=catalog,
        response=response,
        top_k=top_k,
        use_explanation=use_explanation,
    )
    validation_time = time.perf_counter() - validation_start
    _emit(on_event, 2, "validation", "completed", time_taken=validation_time)

    total_time = time.perf_counter() - start
    return {
        "recommendations": recommendations,
        "query": query,
        "total_results": len(recommendations),
        "pipeline_mode": "cached_context",
        "search_method": SEARCH_METHOD,
        "processing_time": {
            "total": round(total_time, 4),
            "context_time": round(context_time, 4),
            "llm_time": round(llm_time, 4),
            "validation_time": round(validation_time, 4),
        },
        "usage": usage.to_dict(),
    }
