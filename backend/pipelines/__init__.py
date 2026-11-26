"""Pipeline dispatch for the two selectable DeepSeek architectures."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from backend.catalog import Catalog
from backend.config import DEFAULT_TOP_K, get_settings, validate_mode
from backend.llm_client import get_default_llm
from backend.pipelines.agentic_tree import run_agentic_tree
from backend.pipelines.cached_context import run_cached_context

SEARCH_METHODS = {
    "cached_context": "Single-Call Cached Long-Context (DeepSeek)",
    "agentic_tree": "Agentic Tree RAG (Scout + Deep Inspector, DeepSeek)",
}

_llm_override: Optional[Any] = None


def set_llm_override(llm: Optional[Any]) -> None:
    """Inject a fake/stub LLM (used by the offline test-suite)."""

    global _llm_override
    _llm_override = llm


def resolve_llm(llm: Optional[Any]) -> Any:
    return llm or _llm_override or get_default_llm()


def run_pipeline(
    mode: Optional[str],
    query: str,
    catalog: Catalog,
    course_tree: Optional[Dict[str, Any]] = None,
    top_k: int = DEFAULT_TOP_K,
    use_explanation: bool = True,
    llm: Optional[Any] = None,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run the selected recommendation pipeline.

    ``on_event`` receives fully-formed progress payloads (``type=progress``)
    so the SSE route can stream them while the pipeline runs in a worker
    thread.
    """

    mode = validate_mode(mode or get_settings().pipeline_mode)
    client = resolve_llm(llm)

    if mode == "cached_context":
        return run_cached_context(
            catalog=catalog,
            query=query,
            top_k=top_k,
            use_explanation=use_explanation,
            llm=client,
            on_event=on_event,
        )

    if course_tree is None:
        raise ValueError(
            "agentic_tree mode requires course_tree.json. "
            "Run 'python scripts/build_course_tree.py' first."
        )
    return run_agentic_tree(
        catalog=catalog,
        course_tree=course_tree,
        query=query,
        top_k=top_k,
        use_explanation=use_explanation,
        llm=client,
        on_event=on_event,
    )


__all__ = [
    "SEARCH_METHODS",
    "run_pipeline",
    "run_cached_context",
    "run_agentic_tree",
    "set_llm_override",
]
