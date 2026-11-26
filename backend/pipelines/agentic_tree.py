"""Option 2: tree-structured metadata + bounded agentic scout pipeline.

Phase 1 scouting is a single LLM call over a compact taxonomy tree plus local
lexical hints.  Out-of-scope queries short-circuit after that call.  Phase 1.5
hydrates at most 12 full course records in pure Python, and Phase 2 runs a
single deep-inspector LLM call over only those candidates.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional

from backend.catalog import (
    STOPWORDS,
    Catalog,
    LexicalHint,
    render_compact_tree,
)
from backend.llm_client import UsageInfo, call_structured
from backend.pipelines.cached_context import (
    _emit,
    build_advisor_system_prompt,
)
from backend.schemas import (
    CourseSelectionLLMResponse,
    ScoutDecision,
    hydrate_selected_courses,
)

SEARCH_METHOD = "Agentic Tree RAG (Scout + Deep Inspector, DeepSeek)"
MAX_AGENT_CANDIDATES = 12
HIGH_CONFIDENCE_LEXICAL_SCORE = 2.0

_SCOUT_PROMPT_CACHE: Dict[tuple, str] = {}


def build_scout_system_prompt(course_tree: Dict[str, Any]) -> str:
    """Static Scout instructions + compact taxonomy tree."""

    return f"""You are a Course Catalog Scout Agent for Skills4Deca, a Baltic construction and built-environment education platform (TalTech, VilniusTech, RTU).

Your job is to decide whether the user's query belongs to the construction/built-environment domain and, if so, shortlist promising courses from the compact taxonomy tree below.

RULES:
- First decide "in_domain". Set it to true only when the query relates to construction, architecture, buildings, housing, civil engineering, building materials, energy/HVAC/solar, IoT/BIM/AI in built environments, sustainability/LCA/decarbonisation, or AEC economics/management.
- Set "in_domain" to false for unrelated domains such as medicine, culinary arts, unrelated software, or unrelated finance. In that case return empty arrays.
- When in domain, select 1 to 3 relevant branch_id values and shortlist 1 to 12 unique course references (Cxx) ordered from most promising to least promising.
- Use both the branch summaries/tags and the Lexical Hints supplied in the user message.
- Never invent course references. Only use references that appear in the tree.

You MUST respond with a single valid JSON object (no markdown fences, no commentary) using exactly this schema:
{{
  "in_domain": true,
  "selected_branches": ["branch_id"],
  "candidate_refs": ["C01", "C02"],
  "scout_reasoning": "One or two sentences explaining the domain decision and shortlist."
}}

COMPACT COURSE TAXONOMY TREE:

{render_compact_tree(course_tree)}"""


def get_scout_system_prompt(course_tree: Dict[str, Any]) -> str:
    """Return a memoised Scout system prompt keyed by tree identity/version."""

    key = (
        id(course_tree),
        course_tree.get("version"),
        course_tree.get("generated_at"),
        course_tree.get("total_unique_courses"),
    )
    prompt = _SCOUT_PROMPT_CACHE.get(key)
    if prompt is None:
        if len(_SCOUT_PROMPT_CACHE) >= 16:
            _SCOUT_PROMPT_CACHE.clear()
        prompt = build_scout_system_prompt(course_tree)
        _SCOUT_PROMPT_CACHE[key] = prompt
    return prompt


def build_scout_user_prompt(
    query: str, top_k: int, hints: List[LexicalHint]
) -> str:
    if hints:
        hint_lines = [
            f'- {hint.course_ref}: "{hint.course_title}" '
            f"(matched: {', '.join(hint.matched_terms) or 'keyword'})"
            for hint in hints
        ]
        hint_text = "\n".join(hint_lines)
    else:
        hint_text = "None"

    return (
        f'User Query: "{query}"\n'
        f"Target Top K: {top_k}\n"
        "Lexical Hints (local keyword matches):\n"
        f"{hint_text}\n\n"
        "Return valid JSON matching the ScoutDecision schema."
    )


def build_inspector_user_prompt(
    catalog: Catalog,
    query: str,
    candidate_refs: List[str],
    top_k: int,
    use_explanation: bool,
) -> str:
    return (
        f'User Query: "{query}"\n'
        f"Max Courses (top_k): {top_k}\n"
        f"Include Explanation: {str(bool(use_explanation)).lower()}\n\n"
        "Candidate Courses (full descriptions):\n\n"
        f"{catalog.candidate_block(candidate_refs)}\n\n"
        "Return valid JSON matching the required schema. If Include Explanation "
        'is false, set "explanation" to an empty string.'
    )


def _dedupe_refs(catalog: Catalog, refs: List[str]) -> List[str]:
    seen = set()
    valid: List[str] = []
    for ref in refs:
        normalised = str(ref).strip().upper()
        if normalised in seen:
            continue
        if normalised not in catalog.ref_to_course:
            continue
        seen.add(normalised)
        valid.append(normalised)
    return valid


def _has_high_confidence_lexical(
    hints: List[LexicalHint], catalog: Catalog, query: str
) -> bool:
    if not hints:
        return False
    top = hints[0]
    if top.score >= HIGH_CONFIDENCE_LEXICAL_SCORE:
        return True
    if len(top.matched_terms) >= 2:
        return True
    # Exact rare keyword match in the title.
    query_terms = {
        term
        for term in re.findall(r"[a-z0-9]+", query.lower())
        if term not in STOPWORDS and len(term) > 2
    }
    return any(term in top.course_title.lower() for term in query_terms)


def _merge_lexical_safety_net(
    catalog: Catalog,
    refs: List[str],
    hints: List[LexicalHint],
    query: str,
) -> List[str]:
    """Append strong lexical matches that the Scout missed (max 12 total)."""

    merged = list(refs)
    for hint in hints[:2]:
        if len(merged) >= MAX_AGENT_CANDIDATES:
            break
        if hint.course_ref in merged:
            continue
        if len(hint.matched_terms) >= 2 or _has_high_confidence_lexical(
            [hint], catalog, query
        ):
            merged.append(hint.course_ref)
    return merged[:MAX_AGENT_CANDIDATES]


def _trace(
    scout: Optional[ScoutDecision],
    hints: List[LexicalHint],
    candidates: List[str],
    hydrated_count: int,
    short_circuited: bool,
) -> Dict[str, Any]:
    return {
        "in_domain": bool(scout.in_domain) if scout else False,
        "selected_branches": list(scout.selected_branches) if scout else [],
        "lexical_hints": [hint.to_dict() for hint in hints[:5]],
        "scouted_candidates": list(candidates),
        "hydrated_count": hydrated_count,
        "scout_reasoning": scout.scout_reasoning if scout else "",
        "short_circuited": short_circuited,
    }


def run_agentic_tree(
    catalog: Catalog,
    course_tree: Dict[str, Any],
    query: str,
    top_k: int = 5,
    use_explanation: bool = True,
    llm: Any = None,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute the bounded 2-phase agentic tree pipeline."""

    start = time.perf_counter()
    total_usage = UsageInfo()

    # ------------------------------------------------------------------
    # Phase 1: Tree Scout
    # ------------------------------------------------------------------
    _emit(
        on_event,
        0,
        "tree_scouting",
        "starting",
        message="Scouting course taxonomy tree for relevant domains...",
    )
    lexical_start = time.perf_counter()
    hints = catalog.lexical_search(query, top_k=5)
    lexical_time = time.perf_counter() - lexical_start

    scout_start = time.perf_counter()
    scout, usage = call_structured(
        llm=llm,
        system_prompt=get_scout_system_prompt(course_tree),
        user_prompt=build_scout_user_prompt(query, top_k, hints),
        schema=ScoutDecision,
        temperature=0.0,
        max_tokens=600,
    )
    total_usage.add(usage)
    scout_time = time.perf_counter() - scout_start
    _emit(on_event, 0, "tree_scouting", "completed", time_taken=scout_time)

    valid_refs = _dedupe_refs(catalog, scout.candidate_refs)
    short_circuited = bool(
        (not scout.in_domain)
        or (not valid_refs and not _has_high_confidence_lexical(hints, catalog, query))
    )

    # ------------------------------------------------------------------
    # Phase 1.5: Candidate hydration
    # ------------------------------------------------------------------
    _emit(
        on_event,
        1,
        "candidate_retrieval",
        "starting",
        message="Loading full syllabi for shortlisted candidate courses...",
    )
    retrieval_start = time.perf_counter()
    if short_circuited:
        hydrated_refs: List[str] = []
    else:
        hydrated_refs = _merge_lexical_safety_net(
            catalog, valid_refs, hints, query
        )
        hydrated_refs = hydrated_refs[:MAX_AGENT_CANDIDATES]
    retrieval_time = time.perf_counter() - retrieval_start
    _emit(
        on_event,
        1,
        "candidate_retrieval",
        "completed",
        time_taken=0.0 if short_circuited else retrieval_time,
        details={"candidates": len(hydrated_refs)},
    )

    # ------------------------------------------------------------------
    # Phase 2: Deep Inspector & Advisor
    # ------------------------------------------------------------------
    _emit(
        on_event,
        2,
        "deep_validation",
        "starting",
        message="Deep-inspecting shortlisted courses and generating explanations...",
    )

    if short_circuited:
        _emit(on_event, 2, "deep_validation", "completed", time_taken=0.0)
        total_time = time.perf_counter() - start
        return {
            "recommendations": [],
            "query": query,
            "total_results": 0,
            "pipeline_mode": "agentic_tree",
            "search_method": SEARCH_METHOD,
            "processing_time": {
                "total": round(total_time, 4),
                "scout_time": round(scout_time, 4),
                "lexical_time": round(lexical_time, 6),
                "retrieval_time": round(retrieval_time, 6),
                "inspector_time": 0.0,
            },
            "usage": total_usage.to_dict(),
            "agent_trace": _trace(
                scout, hints, valid_refs, len(hydrated_refs), True
            ),
        }

    inspector_start = time.perf_counter()
    response, usage = call_structured(
        llm=llm,
        system_prompt=build_advisor_system_prompt(),
        user_prompt=build_inspector_user_prompt(
            catalog, query, hydrated_refs, top_k, use_explanation
        ),
        schema=CourseSelectionLLMResponse,
        temperature=0.1,
        max_tokens=1800,
    )
    total_usage.add(usage)
    recommendations = hydrate_selected_courses(
        catalog=catalog,
        response=response,
        top_k=top_k,
        use_explanation=use_explanation,
    )
    inspector_time = time.perf_counter() - inspector_start
    _emit(
        on_event, 2, "deep_validation", "completed", time_taken=inspector_time
    )

    total_time = time.perf_counter() - start
    return {
        "recommendations": recommendations,
        "query": query,
        "total_results": len(recommendations),
        "pipeline_mode": "agentic_tree",
        "search_method": SEARCH_METHOD,
        "processing_time": {
            "total": round(total_time, 4),
            "scout_time": round(scout_time, 4),
            "lexical_time": round(lexical_time, 6),
            "retrieval_time": round(retrieval_time, 6),
            "inspector_time": round(inspector_time, 4),
        },
        "usage": total_usage.to_dict(),
        "agent_trace": _trace(
            scout, hints, valid_refs, len(hydrated_refs), False
        ),
    }
