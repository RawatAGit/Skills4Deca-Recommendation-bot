"""Pipeline behaviour with a mocked DeepSeek client (no network)."""

from __future__ import annotations

import json

from backend.catalog import Catalog
from backend.pipelines.agentic_tree import run_agentic_tree
from backend.pipelines.cached_context import run_cached_context

from conftest import selection_response, scout_response


# ----------------------------------------------------------------------------
# Option 1: cached_context
# ----------------------------------------------------------------------------


def test_cached_system_prompt_is_byte_identical_across_queries(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory([selection_response(), selection_response()])

    run_cached_context(catalog, "query alpha", top_k=3, use_explanation=True, llm=fake)
    run_cached_context(catalog, "query beta", top_k=7, use_explanation=False, llm=fake)

    assert len(fake.calls) == 2
    assert fake.calls[0]["system_prompt"] == fake.calls[1]["system_prompt"]
    assert "query alpha" not in fake.calls[0]["system_prompt"]
    assert "top_k" not in fake.calls[0]["system_prompt"].lower()
    assert "query alpha" in fake.calls[0]["user_prompt"]
    assert "query beta" in fake.calls[1]["user_prompt"]


def test_cached_guardrails_filter_threshold_unknown_and_duplicates(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory(
        [
            {
                "selected_courses": [
                    {
                        "course_ref": "C01",
                        "relevance_score": 0.88,
                        "matched_concepts": ["a", "b"],
                        "selection_reason": "Direct match.",
                        "explanation": "Great fit.",
                    },
                    {
                        "course_ref": "C02",
                        "relevance_score": 0.55,
                        "matched_concepts": ["c"],
                        "selection_reason": "Below threshold.",
                        "explanation": "Not relevant.",
                    },
                    {
                        "course_ref": "C99",
                        "relevance_score": 0.95,
                        "matched_concepts": ["d"],
                        "selection_reason": "Unknown ref.",
                        "explanation": "Should be dropped.",
                    },
                    {
                        "course_ref": "C01",
                        "relevance_score": 0.60,
                        "matched_concepts": ["e"],
                        "selection_reason": "Duplicate lower score.",
                        "explanation": "Should be dropped.",
                    },
                ]
            }
        ]
    )

    result = run_cached_context(
        catalog, "anything", top_k=5, use_explanation=True, llm=fake
    )

    assert result["total_results"] == 1
    recommendation = result["recommendations"][0]
    assert recommendation["llm_relevance_score"] == 0.88
    assert recommendation["course_id"] == catalog.ref_to_course["C01"].course_id
    assert result["usage"]["total_llm_calls"] == 1


def test_cached_retries_once_on_invalid_json(catalog: Catalog, fake_llm_factory):
    fake = fake_llm_factory(["this is not json", selection_response()])

    result = run_cached_context(
        catalog, "BIM", top_k=5, use_explanation=True, llm=fake
    )

    assert len(fake.calls) == 2
    assert result["total_results"] == 1
    assert result["usage"]["total_llm_calls"] == 2


def test_cached_normalises_lowercase_whitespace_ref(
    catalog: Catalog, fake_llm_factory
):
    fake = fake_llm_factory([selection_response(ref=" c01 ", score=0.91)])

    result = run_cached_context(
        catalog, "digital twins", top_k=5, use_explanation=True, llm=fake
    )

    assert result["total_results"] == 1
    assert result["recommendations"][0]["course_id"] == catalog.ref_to_course["C01"].course_id


def test_cached_out_of_scope_returns_empty(catalog: Catalog, fake_llm_factory):
    fake = fake_llm_factory([{"selected_courses": []}])

    result = run_cached_context(
        catalog, "French pastry baking", top_k=5, use_explanation=True, llm=fake
    )

    assert result["recommendations"] == []
    assert result["total_results"] == 0


def test_cached_emits_expected_progress_steps(catalog: Catalog, fake_llm_factory):
    fake = fake_llm_factory([selection_response()])
    events = []

    run_cached_context(
        catalog,
        "solar",
        top_k=5,
        use_explanation=True,
        llm=fake,
        on_event=events.append,
    )

    pairs = [(event["step_id"], event["status"]) for event in events]
    assert pairs == [
        (0, "starting"),
        (0, "completed"),
        (1, "starting"),
        (1, "completed"),
        (2, "starting"),
        (2, "completed"),
    ]


# ----------------------------------------------------------------------------
# Option 2: agentic_tree
# ----------------------------------------------------------------------------


def test_agentic_happy_path_uses_two_calls(
    catalog: Catalog, course_tree, fake_llm_factory
):
    fake = fake_llm_factory(
        [
            scout_response(in_domain=True, refs=["C01", "C02"]),
            selection_response(ref="C01", score=0.91),
        ]
    )

    result = run_agentic_tree(
        catalog=catalog,
        course_tree=course_tree,
        query="BIM and digital twins for smart housing",
        top_k=5,
        use_explanation=True,
        llm=fake,
    )

    assert len(fake.calls) == 2
    assert result["usage"]["total_llm_calls"] == 2
    assert result["agent_trace"]["short_circuited"] is False
    assert result["total_results"] == 1

    inspector_user_prompt = fake.calls[1]["user_prompt"]
    assert "C01" in inspector_user_prompt
    assert "C49" not in inspector_user_prompt
    assert "Full Course Catalog" not in inspector_user_prompt


def test_agentic_short_circuits_out_of_scope(
    catalog: Catalog, course_tree, fake_llm_factory
):
    fake = fake_llm_factory(
        [scout_response(in_domain=False, refs=[])]
    )
    events = []

    result = run_agentic_tree(
        catalog=catalog,
        course_tree=course_tree,
        query="medical cardiology and surgical pharmacology",
        top_k=5,
        use_explanation=True,
        llm=fake,
        on_event=events.append,
    )

    assert len(fake.calls) == 1
    assert result["usage"]["total_llm_calls"] == 1
    assert result["recommendations"] == []
    assert result["agent_trace"]["short_circuited"] is True
    assert result["agent_trace"]["in_domain"] is False

    pairs = [(event["step_id"], event["status"]) for event in events]
    assert pairs == [
        (0, "starting"),
        (0, "completed"),
        (1, "starting"),
        (1, "completed"),
        (2, "starting"),
        (2, "completed"),
    ]


def test_agentic_candidate_cap(catalog: Catalog, course_tree, fake_llm_factory):
    all_refs = [record.ref for record in catalog.records]
    fake = fake_llm_factory(
        [
            scout_response(in_domain=True, refs=all_refs[:12]),
            {"selected_courses": []},
        ]
    )

    result = run_agentic_tree(
        catalog=catalog,
        course_tree=course_tree,
        query="solar energy materials structures buildings",
        top_k=5,
        use_explanation=True,
        llm=fake,
    )

    assert result["agent_trace"]["hydrated_count"] <= 12
    assert result["usage"]["total_llm_calls"] == 2


def test_agentic_truncates_oversized_scout_lists(
    catalog: Catalog, course_tree, fake_llm_factory
):
    all_refs = [f" {record.ref.lower()} " for record in catalog.records]
    fake = fake_llm_factory(
        [
            {
                "in_domain": True,
                "selected_branches": [
                    "bim_digital_twins",
                    "energy_hvac_solar",
                    "smart_buildings_iot_ai",
                    "circular_lca_decarbonisation",
                    "economics_policy_management",
                ],
                "candidate_refs": all_refs[:16],
                "scout_reasoning": "Broad match across many branches.",
            },
            {"selected_courses": []},
        ]
    )

    result = run_agentic_tree(
        catalog=catalog,
        course_tree=course_tree,
        query="buildings energy bim",
        top_k=5,
        use_explanation=True,
        llm=fake,
    )

    assert len(result["agent_trace"]["selected_branches"]) == 4
    assert result["agent_trace"]["hydrated_count"] <= 12
    assert result["usage"]["total_llm_calls"] == 2


def test_agentic_merges_high_confidence_lexical_hints(
    catalog: Catalog, course_tree, fake_llm_factory
):
    fake = fake_llm_factory(
        [
            scout_response(in_domain=True, refs=[]),
            selection_response(ref="C31", score=0.85),
        ]
    )

    result = run_agentic_tree(
        catalog=catalog,
        course_tree=course_tree,
        query="ultrasonic non-destructive testing",
        top_k=5,
        use_explanation=True,
        llm=fake,
    )

    # Scout returned no refs, but the lexical net is strong enough to proceed.
    assert result["agent_trace"]["short_circuited"] is False
    assert result["agent_trace"]["hydrated_count"] >= 1
    assert result["usage"]["total_llm_calls"] == 2
