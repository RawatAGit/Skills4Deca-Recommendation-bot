"""Integrity checks for the offline-generated taxonomy tree."""

from __future__ import annotations

from typing import Any, Dict

from backend.catalog import Catalog, render_compact_tree


def _leaves(tree: Dict[str, Any]):
    for branch in tree["branches"]:
        for leaf in branch.get("courses", []):
            yield branch, leaf


def test_tree_shape(course_tree: Dict[str, Any]):
    branches = course_tree["branches"]
    assert 6 <= len(branches) <= 8
    assert course_tree["version"] == "1.0"
    assert course_tree["total_unique_courses"] == 49
    branch_ids = [branch["branch_id"] for branch in branches]
    assert branch_ids == [
        "bim_digital_twins",
        "energy_hvac_solar",
        "smart_buildings_iot_ai",
        "circular_lca_decarbonisation",
        "sustainable_structural_materials",
        "envelope_renovation_iaq",
        "economics_policy_management",
    ]


def test_full_catalog_coverage(catalog: Catalog, course_tree: Dict[str, Any]):
    expected = set(catalog.id_to_ref.keys())
    seen = {leaf["course_id"] for _, leaf in _leaves(course_tree)}
    assert seen == expected
    assert len(seen) == 49


def test_leaf_metadata_matches_catalog(catalog: Catalog, course_tree: Dict[str, Any]):
    for _, leaf in _leaves(course_tree):
        record = catalog.ref_to_course[catalog.id_to_ref[leaf["course_id"]]]
        assert leaf["ref"] == record.ref
        assert leaf["title"] == record.course_title
        assert leaf["university_short"] == record.university_short
        assert len(leaf["summary"].split()) <= 25
        assert len([tag for tag in leaf["tags"] if tag.strip()]) >= 3


def test_no_course_appears_more_than_twice(course_tree: Dict[str, Any]):
    occurrences: Dict[str, int] = {}
    for _, leaf in _leaves(course_tree):
        occurrences[leaf["course_id"]] = occurrences.get(leaf["course_id"], 0) + 1
    assert max(occurrences.values()) <= 2


def test_compact_tree_size(course_tree: Dict[str, Any]):
    assert len(render_compact_tree(course_tree)) <= 14000


def test_tree_summaries_and_tags_are_high_signal(course_tree: Dict[str, Any]):
    dangling_stopwords = {"and", "in", "of", "for", "to", "with", "on"}
    for _, leaf in _leaves(course_tree):
        summary = leaf["summary"]
        assert not summary.endswith("..."), (leaf["ref"], summary)
        assert not summary.lower().startswith("this digital course is designed"), (
            leaf["ref"],
            summary,
        )
        for tag in leaf["tags"]:
            last_word = tag.strip().lower().split()[-1]
            assert last_word not in dangling_stopwords, (leaf["ref"], tag)
