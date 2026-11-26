"""Course catalog loading and deterministic references.

The catalog is the single source of truth for course metadata.  Courses are
sorted lexicographically by ``course_id`` and assigned stable ``C01``..``C49``
reference codes so that LLM prompts never have to reproduce fragile IDs
(spaces, leading ``!``, Baltic Unicode, punctuation).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence


def truncate_at_sentence(text: str, max_chars: int = 500) -> str:
    """Intelligently truncate text at a sentence boundary."""

    text = text or ""
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars]
    boundary = max(
        truncated.rfind("."),
        truncated.rfind("!"),
        truncated.rfind("?"),
    )
    if boundary > max_chars * 0.7:
        return text[: boundary + 1]
    return truncated.rstrip() + "..."


@dataclass
class CourseRecord:
    """Canonical, hydrated course metadata."""

    ref: str
    course_id: str
    course_title: str
    university: str
    university_short: str
    description: str
    coordinator: str = ""
    topics_covered: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        return truncate_at_sentence(self.description, max_chars=500)


class Catalog:
    """Loaded course catalog with reference mapping."""

    def __init__(self, records: Sequence[CourseRecord]):
        self.records: List[CourseRecord] = list(records)
        self.ref_to_course: Dict[str, CourseRecord] = {
            record.ref: record for record in self.records
        }
        self.id_to_ref: Dict[str, str] = {
            record.course_id: record.ref for record in self.records
        }

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "Catalog":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        courses = payload.get("courses") if isinstance(payload, dict) else None
        if courses is None and isinstance(payload, dict):
            courses = payload
        if not isinstance(courses, dict):
            raise ValueError(f"Invalid course metadata format in {path}")

        records: List[CourseRecord] = []
        for index, course_id in enumerate(sorted(courses.keys()), start=1):
            raw = courses[course_id] or {}
            description = (
                str(raw.get("description") or raw.get("enhanced_description") or "")
            ).strip()
            topics = [
                str(topic).strip()
                for topic in (raw.get("topics_covered") or [])
                if str(topic).strip()
            ]
            records.append(
                CourseRecord(
                    ref=f"C{index:02d}",
                    course_id=course_id,
                    course_title=str(
                        raw.get("course_title")
                        or raw.get("title")
                        or "Unknown Course"
                    ).strip(),
                    university=str(
                        raw.get("university")
                        or raw.get("university_name")
                        or "Unknown University"
                    ).strip(),
                    university_short=str(
                        raw.get("university_short")
                        or raw.get("university_abbr")
                        or ""
                    ).strip(),
                    description=description,
                    coordinator=str(raw.get("coordinator") or "").strip(),
                    topics_covered=topics,
                    raw=raw,
                )
            )

        if not records:
            raise ValueError(f"No courses found in {path}")
        return cls(records)

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------
    def canonical_catalog_text(self) -> str:
        """Render the full catalog deterministically (cache-critical prefix)."""

        lines: List[str] = []
        for record in self.records:
            topics = (
                ", ".join(record.topics_covered)
                if record.topics_covered
                else "(see description above)"
            )
            lines.append(
                f"[{record.ref}] {record.course_title} | "
                f"{record.university} ({record.university_short})"
            )
            if record.coordinator:
                lines.append(f"Coordinator: {record.coordinator}")
            lines.append(f"Description: {record.description}")
            lines.append(f"Topics: {topics}")
            lines.append("")
        return "\n".join(lines).strip()
