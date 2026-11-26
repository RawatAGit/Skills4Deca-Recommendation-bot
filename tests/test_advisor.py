"""Advisor behaviour with a mocked DeepSeek client (no network)."""

from __future__ import annotations

import pytest

from backend.advisor import chat, normalise_chat_messages, recommend
from backend.catalog import Catalog

from conftest import recommend_response


# ----------------------------------------------------------------------------
# Prompt caching
# ----------------------------------------------------------------------------


def test_system_prompt_is_byte_identical_across_queries(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory([recommend_response(), recommend_response()])

    recommend(catalog, "query alpha", top_k=3, llm=fake)
    recommend(catalog, "query beta", top_k=7, llm=fake)

    first, second = fake.calls
    assert first["system_prompt"] == second["system_prompt"]
    assert "query alpha" not in first["system_prompt"]
    assert "query alpha" in first["messages"][1]["content"]
    assert "query beta" in second["messages"][1]["content"]


def test_recommend_and_chat_share_the_catalog_prefix(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory([recommend_response(), "A reply."])

    recommend(catalog, "BIM", llm=fake)
    chat(catalog, [{"role": "user", "content": "Tell me more"}], query="BIM", llm=fake)

    recommend_prompt = fake.calls[0]["system_prompt"]
    chat_prompt = fake.calls[1]["system_prompt"]
    shared = recommend_prompt.index("TASK:")
    assert chat_prompt[:shared] == recommend_prompt[:shared]
    assert "C49" in recommend_prompt[:shared]


# ----------------------------------------------------------------------------
# Recommendation guardrails
# ----------------------------------------------------------------------------


def test_guardrails_filter_threshold_unknown_and_duplicates(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory(
        [
            {
                "recommended": [
                    {"course_ref": "C01", "relevance_score": 0.88, "reason": "Direct match."},
                    {"course_ref": "C02", "relevance_score": 0.55, "reason": "Below threshold."},
                    {"course_ref": "C99", "relevance_score": 0.95, "reason": "Unknown ref."},
                    {"course_ref": "C01", "relevance_score": 0.60, "reason": "Duplicate."},
                ],
                "related": [],
            }
        ]
    )

    result = recommend(catalog, "anything", top_k=5, llm=fake)

    assert result["total_results"] == 1
    recommendation = result["recommendations"][0]
    assert recommendation["relevance_score"] == 0.88
    assert recommendation["course_id"] == catalog.ref_to_course["C01"].course_id
    assert result["usage"]["total_llm_calls"] == 1


def test_related_courses_exclude_recommended_unknown_and_are_capped(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory(
        [recommend_response(ref="C01", related=["C01", "C99", "C02", "C03", "C04", "C05"])]
    )

    result = recommend(catalog, "digital twins", llm=fake)

    related_ids = [item["course_id"] for item in result["related_courses"]]
    expected = [catalog.ref_to_course[ref].course_id for ref in ("C02", "C03", "C04")]
    assert related_ids == expected
    assert all(item["reason"] for item in result["related_courses"])


def test_related_courses_dropped_when_nothing_recommended(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory(
        [{"recommended": [], "related": [{"course_ref": "C02", "reason": "x"}]}]
    )

    result = recommend(catalog, "French pastry baking", llm=fake)

    assert result["recommendations"] == []
    assert result["related_courses"] == []


def test_retries_once_on_invalid_json(catalog: Catalog, fake_llm_factory):
    fake = fake_llm_factory(["this is not json", recommend_response()])

    result = recommend(catalog, "BIM", llm=fake)

    assert len(fake.calls) == 2
    assert result["total_results"] == 1
    assert result["usage"]["total_llm_calls"] == 2


def test_normalises_lowercase_whitespace_ref(catalog: Catalog, fake_llm_factory):
    fake = fake_llm_factory([recommend_response(ref=" c01 ", score=0.91)])

    result = recommend(catalog, "digital twins", llm=fake)

    assert result["recommendations"][0]["course_id"] == catalog.ref_to_course["C01"].course_id


def test_repeated_query_is_served_from_cache(catalog: Catalog, fake_llm_factory):
    fake = fake_llm_factory([recommend_response()])

    first = recommend(catalog, "Solar  Energy", llm=fake)
    second = recommend(catalog, "solar energy", llm=fake)

    assert len(fake.calls) == 1
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["recommendations"] == first["recommendations"]


def test_cache_can_be_bypassed(catalog: Catalog, fake_llm_factory):
    fake = fake_llm_factory([recommend_response(), recommend_response()])

    recommend(catalog, "solar", llm=fake, use_cache=False)
    recommend(catalog, "solar", llm=fake, use_cache=False)

    assert len(fake.calls) == 2


# ----------------------------------------------------------------------------
# Follow-up chat
# ----------------------------------------------------------------------------


def test_chat_includes_search_context_and_history(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory(["Start with the BIM course."])
    recommended = [catalog.ref_to_course["C05"].course_id]
    history = [
        {"role": "user", "content": "Which first?"},
        {"role": "assistant", "content": "Depends."},
        {"role": "user", "content": "I am a beginner."},
    ]

    result = chat(
        catalog,
        history,
        query="BIM for housing",
        recommended_ids=recommended,
        related_ids=["not-a-real-id"],
        llm=fake,
    )

    assert result["reply"] == "Start with the BIM course."
    call = fake.calls[0]
    assert call["json_mode"] is False
    assert call["messages"][1:] == history
    assert 'searched for: "BIM for housing"' in call["system_prompt"]
    assert f"[C05] {catalog.ref_to_course['C05'].course_title}" in call["system_prompt"]
    assert "not-a-real-id" not in call["system_prompt"]


def test_normalise_chat_messages_trims_and_validates():
    raw = (
        [{"role": "assistant", "content": "leading assistant is dropped"}]
        + [{"role": "system", "content": "ignored"}, "junk"]
        + [{"role": "user", "content": "x" * 5000}]
    )
    messages = normalise_chat_messages(raw)
    assert messages == [{"role": "user", "content": "x" * 2000}]

    long_history = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"m{index}"}
        for index in range(31)
    ]
    trimmed = normalise_chat_messages(long_history)
    assert len(trimmed) <= 12
    assert trimmed[0]["role"] == "user"
    assert trimmed[-1]["content"] == "m30"


@pytest.mark.parametrize(
    "raw",
    [None, "hello", [], [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]],
)
def test_normalise_chat_messages_rejects_unusable_history(raw):
    with pytest.raises(ValueError):
        normalise_chat_messages(raw)
