"""Pydantic schemas for LLM outputs plus response hydration helpers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from backend.catalog import Catalog, CourseRecord
from backend.config import MIN_RELEVANCE_SCORE

DEFAULT_EXPLANATION = (
    "This course matches your search criteria and may be relevant to your "
    "professional development goals."
)


class CachedCourseSelection(BaseModel):
    """One selected course returned by either advisor pipeline."""

    course_ref: str = Field(..., pattern=r"^C\d{2}$")
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    matched_concepts: List[str] = Field(default_factory=list)
    selection_reason: str = Field(..., min_length=1)
    explanation: str = Field(default="")

    @field_validator("course_ref", mode="before")
    @classmethod
    def _normalise_ref(cls, value: Any) -> str:
        return str(value or "").strip().upper()

    @field_validator("matched_concepts")
    @classmethod
    def _cap_concepts(cls, value: List[str]) -> List[str]:
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        return cleaned[:6]

    @field_validator("selection_reason", "explanation")
    @classmethod
    def _strip_strings(cls, value: str) -> str:
        return (value or "").strip()


class CourseSelectionLLMResponse(BaseModel):
    """Structured JSON response shared by both advisor prompts."""

    selected_courses: List[CachedCourseSelection] = Field(default_factory=list)


class ScoutDecision(BaseModel):
    """Phase 1 tree-scout decision for the agentic pipeline."""

    in_domain: bool
    selected_branches: List[str] = Field(default_factory=list)
    candidate_refs: List[str] = Field(default_factory=list)
    scout_reasoning: str = Field(..., min_length=1)

    @field_validator("selected_branches")
    @classmethod
    def _normalise_branches(cls, value: List[str]) -> List[str]:
        seen = set()
        cleaned: List[str] = []
        for item in value:
            branch = str(item or "").strip()
            if branch and branch not in seen:
                seen.add(branch)
                cleaned.append(branch)
        return cleaned[:4]

    @field_validator("candidate_refs")
    @classmethod
    def _normalise_candidate_refs(cls, value: List[str]) -> List[str]:
        seen = set()
        cleaned: List[str] = []
        for item in value:
            ref = str(item or "").strip().upper()
            if ref and ref not in seen:
                seen.add(ref)
                cleaned.append(ref)
        return cleaned[:12]

    @field_validator("scout_reasoning")
    @classmethod
    def _strip_reasoning(cls, value: str) -> str:
        return (value or "").strip()


def format_course_response(
    record: CourseRecord,
    relevance_score: float,
    selection_reason: str,
    explanation: str,
    matched_concepts: Optional[List[str]] = None,
    use_explanation: bool = True,
) -> Dict[str, Any]:
    """Build a response item containing every field the React UI consumes."""

    score = round(float(relevance_score), 4)
    cleaned_explanation = ""
    if use_explanation:
        cleaned_explanation = (
            (explanation or "").strip()
            or (selection_reason or "").strip()
            or DEFAULT_EXPLANATION
        )

    concepts = [str(item).strip() for item in (matched_concepts or [])]
    concepts = [item for item in concepts if item][:5]

    return {
        "course_id": record.course_id,
        "course_title": record.course_title,
        "university": record.university,
        "university_short": record.university_short,
        "description": record.description,
        "course_summary": record.summary,
        "reranker_score": score,
        "llm_relevance_score": score,
        "llm_selection_reason": (selection_reason or "").strip(),
        "explanation": cleaned_explanation,
        "theme_match": round(score * 100, 1),
        "subtopic_coverage": round(score * 100, 1),
        "topics_covered": list(record.topics_covered),
        "matched_concepts": concepts,
    }


def hydrate_selected_courses(
    catalog: Catalog,
    response: CourseSelectionLLMResponse,
    top_k: int,
    use_explanation: bool,
) -> List[Dict[str, Any]]:
    """Apply Python guardrails and hydrate the final recommendations.

    Guardrails (deterministic, independent of the LLM):
    * drop unknown ``course_ref`` values,
    * deduplicate by ref keeping the highest score,
    * enforce ``relevance_score >= 0.70``,
    * sort descending and slice ``[:top_k]``.
    """

    best_by_ref: Dict[str, CachedCourseSelection] = {}
    for item in response.selected_courses:
        if item.course_ref not in catalog.ref_to_course:
            continue
        existing = best_by_ref.get(item.course_ref)
        if existing is None or item.relevance_score > existing.relevance_score:
            best_by_ref[item.course_ref] = item

    ranked = sorted(
        best_by_ref.values(), key=lambda item: item.relevance_score, reverse=True
    )

    recommendations: List[Dict[str, Any]] = []
    for item in ranked:
        if item.relevance_score < MIN_RELEVANCE_SCORE:
            continue
        record = catalog.ref_to_course[item.course_ref]
        recommendations.append(
            format_course_response(
                record=record,
                relevance_score=item.relevance_score,
                selection_reason=item.selection_reason,
                explanation=item.explanation,
                matched_concepts=item.matched_concepts,
                use_explanation=use_explanation,
            )
        )
        if len(recommendations) >= top_k:
            break

    return recommendations
