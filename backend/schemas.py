"""Pydantic schemas for LLM outputs plus response hydration helpers."""

from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field, field_validator

from backend.catalog import Catalog, CourseRecord
from backend.config import MAX_RELATED_COURSES, MIN_RELEVANCE_SCORE


class RecommendedCourse(BaseModel):
    """One directly matching course chosen by the advisor."""

    course_ref: str = Field(..., pattern=r"^C\d{2}$")
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    matched_concepts: List[str] = Field(default_factory=list)
    reason: str = Field(..., min_length=1)

    @field_validator("course_ref", mode="before")
    @classmethod
    def _normalise_ref(cls, value: Any) -> str:
        return str(value or "").strip().upper()

    @field_validator("matched_concepts")
    @classmethod
    def _cap_concepts(cls, value: List[str]) -> List[str]:
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        return cleaned[:5]

    @field_validator("reason")
    @classmethod
    def _strip_reason(cls, value: str) -> str:
        return (value or "").strip()


class RelatedCourse(BaseModel):
    """An adjacent course worth a look that is not a direct match."""

    course_ref: str = Field(..., pattern=r"^C\d{2}$")
    reason: str = Field(..., min_length=1)

    @field_validator("course_ref", mode="before")
    @classmethod
    def _normalise_ref(cls, value: Any) -> str:
        return str(value or "").strip().upper()

    @field_validator("reason")
    @classmethod
    def _strip_reason(cls, value: str) -> str:
        return (value or "").strip()


class RecommendationLLMResponse(BaseModel):
    """Structured JSON response of the recommendation prompt."""

    recommended: List[RecommendedCourse] = Field(default_factory=list)
    related: List[RelatedCourse] = Field(default_factory=list)


def _course_fields(record: CourseRecord) -> Dict[str, Any]:
    return {
        "course_id": record.course_id,
        "course_title": record.course_title,
        "university": record.university,
        "university_short": record.university_short,
        "course_summary": record.summary,
    }


def hydrate_recommendations(
    catalog: Catalog,
    response: RecommendationLLMResponse,
    top_k: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply Python guardrails and hydrate recommended + related courses.

    Guardrails (deterministic, independent of the LLM):
    * drop unknown ``course_ref`` values,
    * deduplicate by ref keeping the highest score,
    * enforce ``relevance_score >= 0.70``,
    * sort descending and slice ``[:top_k]``,
    * related courses never repeat a recommendation and are capped.
    """

    best_by_ref: Dict[str, RecommendedCourse] = {}
    for item in response.recommended:
        if item.course_ref not in catalog.ref_to_course:
            continue
        existing = best_by_ref.get(item.course_ref)
        if existing is None or item.relevance_score > existing.relevance_score:
            best_by_ref[item.course_ref] = item

    ranked = sorted(
        best_by_ref.values(), key=lambda item: item.relevance_score, reverse=True
    )
    ranked = [item for item in ranked if item.relevance_score >= MIN_RELEVANCE_SCORE]
    ranked = ranked[:top_k]

    recommendations = [
        {
            **_course_fields(catalog.ref_to_course[item.course_ref]),
            "relevance_score": round(item.relevance_score, 4),
            "reason": item.reason,
            "matched_concepts": item.matched_concepts,
        }
        for item in ranked
    ]

    # Related suggestions only make sense alongside real matches.
    related: List[Dict[str, Any]] = []
    if recommendations:
        seen = {item.course_ref for item in ranked}
        for item in response.related:
            if item.course_ref in seen or item.course_ref not in catalog.ref_to_course:
                continue
            seen.add(item.course_ref)
            related.append(
                {
                    **_course_fields(catalog.ref_to_course[item.course_ref]),
                    "reason": item.reason,
                }
            )
            if len(related) >= MAX_RELATED_COURSES:
                break

    return recommendations, related
