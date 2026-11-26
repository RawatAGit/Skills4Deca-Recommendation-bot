"""Course catalog loading, deterministic references, and lexical search.

The catalog is the single source of truth for course metadata.  Courses are
sorted lexicographically by ``course_id`` and assigned stable ``C01``..``C49``
reference codes so that LLM prompts never have to reproduce fragile IDs
(spaces, leading ``!``, Baltic Unicode, punctuation).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "the",
    "and",
    "for",
    "in",
    "of",
    "to",
    "with",
    "a",
    "an",
    "on",
    "by",
    "is",
    "are",
    "as",
    "at",
    "be",
    "or",
    "from",
    "that",
    "this",
    "it",
    "its",
    "into",
    "their",
    "these",
    "those",
    "will",
    "can",
    "using",
    "based",
}

# Local synonym expansion for the lexical safety net (pure Python, optional).
ACRONYM_EXPANSIONS: Dict[str, str] = {
    "pv": "photovoltaic solar",
    "iaq": "indoor air quality",
    "ut": "ultrasonic testing",
    "shm": "structural health monitoring",
    "lca": "life cycle assessment",
    "hvac": "heating ventilation air conditioning",
    "ndt": "non destructive testing",
    "bim": "building information modeling",
    "iot": "internet of things sensors",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "aec": "architecture engineering construction",
    "cpd": "continuing professional development",
}

FIELD_WEIGHTS = {"title": 3.0, "topics": 2.0, "description": 1.0}


def _stem(token: str) -> str:
    """Very small, deterministic singulariser (no external dependencies)."""

    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if (
        len(token) > 4
        and token.endswith("s")
        and not token.endswith(("ss", "is", "us", "as"))
    ):
        return token[:-1]
    return token


def normalize_tokens(text: str, expand_acronyms: bool = False) -> List[str]:
    """Lowercase, tokenise, stem, and optionally expand known acronyms."""

    raw_tokens = TOKEN_RE.findall((text or "").lower())
    tokens: List[str] = []
    for raw in raw_tokens:
        if raw in STOPWORDS:
            continue
        tokens.append(_stem(raw))
        if expand_acronyms and raw in ACRONYM_EXPANSIONS:
            for extra in TOKEN_RE.findall(ACRONYM_EXPANSIONS[raw]):
                if extra not in STOPWORDS:
                    tokens.append(_stem(extra))
    return tokens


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
    topics_covered: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        return truncate_at_sentence(self.description, max_chars=500)


@dataclass
class LexicalHint:
    """A fast local keyword match used as a hint for the tree scout."""

    course_ref: str
    course_id: str
    course_title: str
    score: float
    matched_terms: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ref": self.course_ref,
            "course_id": self.course_id,
            "title": self.course_title,
            "score": round(self.score, 4),
            "matched_terms": list(self.matched_terms),
        }


class Catalog:
    """Loaded course catalog with reference mapping and lexical index."""

    def __init__(self, records: Sequence[CourseRecord]):
        self.records: List[CourseRecord] = list(records)
        self.ref_to_course: Dict[str, CourseRecord] = {
            record.ref: record for record in self.records
        }
        self.id_to_ref: Dict[str, str] = {
            record.course_id: record.ref for record in self.records
        }
        self._title_counts: Dict[str, Counter] = {}
        self._topic_counts: Dict[str, Counter] = {}
        self._description_counts: Dict[str, Counter] = {}
        self._document_frequency: Counter = Counter()
        self._build_lexical_index()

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
                    topics_covered=topics,
                    raw=raw,
                )
            )

        if not records:
            raise ValueError(f"No courses found in {path}")
        return cls(records)

    # ------------------------------------------------------------------
    # Lexical safety net
    # ------------------------------------------------------------------
    def _build_lexical_index(self) -> None:
        for record in self.records:
            title_counts = Counter(normalize_tokens(record.course_title))
            topic_counts = Counter(
                normalize_tokens(" ".join(record.topics_covered))
            )
            description_counts = Counter(normalize_tokens(record.description))

            self._title_counts[record.ref] = title_counts
            self._topic_counts[record.ref] = topic_counts
            self._description_counts[record.ref] = description_counts

            vocabulary = set(title_counts) | set(topic_counts) | set(
                description_counts
            )
            self._document_frequency.update(vocabulary)

    def lexical_search(self, query: str, top_k: int = 5) -> List[LexicalHint]:
        """Return the best keyword matches for ``query`` in ``< 5 ms``.

        Uses IDF-weighted, field-weighted term saturation.  Pure Python; no
        vector store, embedding model, or network call.
        """

        raw_tokens = [
            _stem(token)
            for token in TOKEN_RE.findall((query or "").lower())
            if token not in STOPWORDS
        ]
        query_tokens = normalize_tokens(query, expand_acronyms=True)
        if not query_tokens:
            return []

        unique_tokens = list(dict.fromkeys(query_tokens))
        raw_token_set = set(raw_tokens)
        total_documents = max(1, len(self.records))
        scored: List[LexicalHint] = []

        for record in self.records:
            title_counts = self._title_counts[record.ref]
            topic_counts = self._topic_counts[record.ref]
            description_counts = self._description_counts[record.ref]

            score = 0.0
            matched: List[str] = []
            for token in unique_tokens:
                frequency = self._document_frequency.get(token, 0)
                if frequency == 0:
                    continue

                weighted_tf = (
                    FIELD_WEIGHTS["title"] * title_counts.get(token, 0)
                    + FIELD_WEIGHTS["topics"] * topic_counts.get(token, 0)
                    + FIELD_WEIGHTS["description"] * description_counts.get(token, 0)
                )
                if weighted_tf <= 0:
                    continue

                idf = math.log(1 + total_documents / (1 + frequency))
                score += idf * (weighted_tf / (weighted_tf + 1.2))
                if token in raw_token_set:
                    matched.append(token)

            if score > 0:
                scored.append(
                    LexicalHint(
                        course_ref=record.ref,
                        course_id=record.course_id,
                        course_title=record.course_title,
                        score=score,
                        matched_terms=matched,
                    )
                )

        scored.sort(key=lambda hint: hint.score, reverse=True)
        return scored[:top_k]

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
            lines.append(f"Description: {record.description}")
            lines.append(f"Topics: {topics}")
            lines.append("")
        return "\n".join(lines).strip()

    def candidate_block(self, refs: Iterable[str]) -> str:
        """Render full, un-truncated blocks for the given references."""

        blocks: List[str] = []
        for ref in refs:
            record = self.ref_to_course.get(ref)
            if record is None:
                continue
            topics = (
                ", ".join(record.topics_covered)
                if record.topics_covered
                else "(see description above)"
            )
            blocks.append(
                f"[{record.ref}] {record.course_title} | "
                f"{record.university} ({record.university_short})\n"
                f"Description: {record.description}\n"
                f"Topics: {topics}"
            )
        return "\n\n".join(blocks)


def load_course_tree(path: str) -> Optional[Dict[str, Any]]:
    """Load ``course_tree.json`` if present; never raise."""

    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def render_compact_tree(tree: Dict[str, Any]) -> str:
    """Render the taxonomy tree compactly for the Scout system prompt."""

    lines: List[str] = []
    for branch in tree.get("branches", []):
        lines.append(
            f"## [{branch.get('branch_id', '')}] {branch.get('name', '')}"
        )
        focus = branch.get("description")
        if focus:
            lines.append(f"Focus: {focus}")
        courses = sorted(
            branch.get("courses", []), key=lambda item: item.get("ref", "")
        )
        for course in courses:
            tags = ", ".join(course.get("tags", []))
            lines.append(
                f"- {course.get('ref', '')} | {course.get('university_short', '')} "
                f"| {course.get('title', '')} | {course.get('summary', '')} "
                f"[tags: {tags}]"
            )
        lines.append("")
    return "\n".join(lines).strip()
