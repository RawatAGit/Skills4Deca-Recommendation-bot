"""Catalog loading, deterministic references, and lexical safety net."""

from __future__ import annotations

from backend.catalog import Catalog, truncate_at_sentence


EMPTY_TOPIC_IDS = [
    "Nr. 12_MS10-Digital tools Simo Ilomets",
    "MS7_N2- E-course A Banaitis",
    "MS8_N4- E-course S. Raslanas (1)",
]

EMPTY_ENHANCED_IDS = [
    "Nr. 1_MS8_Roode Liias imp",
    "Nr. 2_MS8_Practical digital twins - Raido Puust",
    "Nr. 3_MS15- Virgo Sulakatko (17.10.25)",
]


def test_catalog_count_and_universities(catalog: Catalog):
    assert len(catalog.records) == 49
    counts = {}
    for record in catalog.records:
        counts[record.university_short] = counts.get(record.university_short, 0) + 1
    assert counts == {"TalTech": 17, "VilniusTech": 18, "RTU": 14}


def test_deterministic_reference_mapping(catalog: Catalog):
    assert [record.ref for record in catalog.records] == [
        f"C{index:02d}" for index in range(1, 50)
    ]
    assert [record.course_id for record in catalog.records] == sorted(
        catalog.id_to_ref.keys()
    )
    assert len(catalog.ref_to_course) == 49
    assert len(catalog.id_to_ref) == 49
    for record in catalog.records:
        assert catalog.ref_to_course[record.ref].course_id == record.course_id
        assert catalog.id_to_ref[record.course_id] == record.ref


def test_duplicate_titles_remain_distinct(catalog: Catalog):
    first = "MS9_N3-E-course D.Kalibatas"
    second = "MS10_N7- E-course N.Lepkova"
    assert first in catalog.id_to_ref and second in catalog.id_to_ref
    assert catalog.id_to_ref[first] != catalog.id_to_ref[second]
    assert catalog.ref_to_course[catalog.id_to_ref[first]].course_title == (
        catalog.ref_to_course[catalog.id_to_ref[second]].course_title
    )

    left = "Nr. 4_A.Prozuments_WP4_MS13"
    right = "! Nr. 4_A.Borodinecs_WP4_MS13"
    assert catalog.id_to_ref[left] != catalog.id_to_ref[right]


def test_edge_case_courses_load_cleanly(catalog: Catalog):
    text = catalog.canonical_catalog_text()
    for course_id in EMPTY_TOPIC_IDS:
        record = catalog.ref_to_course[catalog.id_to_ref[course_id]]
        assert record.description
        assert record.topics_covered == []
        assert f"[{record.ref}]" in text
        assert "(see description above)" in text

    for course_id in EMPTY_ENHANCED_IDS:
        record = catalog.ref_to_course[catalog.id_to_ref[course_id]]
        assert record.description


def test_canonical_catalog_text_is_deterministic(catalog: Catalog):
    assert catalog.canonical_catalog_text() == catalog.canonical_catalog_text()
    assert "C01" in catalog.canonical_catalog_text()
    assert "C49" in catalog.canonical_catalog_text()


def test_lexical_search_finds_empty_topic_blockchain_course(catalog: Catalog):
    hints = catalog.lexical_search("blockchain applications in construction", top_k=5)
    assert hints
    top_ids = [hint.course_id for hint in hints[:3]]
    assert "MS7_N2- E-course A Banaitis" in top_ids


def test_lexical_search_ranks_ultrasonic_first(catalog: Catalog):
    hints = catalog.lexical_search("ultrasonic non-destructive testing", top_k=5)
    assert hints
    assert hints[0].course_id == "Nr. 13_MS12_Ratassepp"


def test_lexical_search_handles_acronyms(catalog: Catalog):
    hints = catalog.lexical_search("BIM digital twins", top_k=5)
    assert hints
    assert any("digital twin" in hint.course_title.lower() or "bim" in hint.course_title.lower() for hint in hints)


def test_truncate_at_sentence_respects_boundary():
    early = truncate_at_sentence("First sentence here. " + ("x" * 600), max_chars=100)
    assert early.endswith("...")

    late = truncate_at_sentence(("y" * 85) + ". " + ("x" * 600), max_chars=100)
    assert late == ("y" * 85) + "."

    assert len(truncate_at_sentence("x" * 600, max_chars=100)) <= 103
