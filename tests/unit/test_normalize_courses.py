"""Unit coverage for pipeline/normalize_courses.py's raw-course-string resolution —
the same class of problem as api/logic.py's raw_course_code (map messy user/RMP text
to a real catalog code), just on the ingest side. Zero prior test coverage before this.
"""
import json

from pipeline.normalize_courses import (
    _explicit_prefix,
    _resolve_one,
    build_index,
    normalize_all_reviews,
)

COURSES = ["COMPSCI 2C03", "COMPSCI 2DM3", "SFWRENG 2DM3", "MATH 1A03"]


# --- build_index ---

def test_build_index_builds_exact_map():
    index = build_index(COURSES)
    assert index["exact"]["COMPSCI2C03"] == "COMPSCI 2C03"
    assert index["exact"]["MATH1A03"] == "MATH 1A03"


def test_build_index_collects_multiple_prefixes_by_code():
    index = build_index(COURSES)
    assert set(index["by_code"]["2DM3"]) == {"COMPSCI 2DM3", "SFWRENG 2DM3"}
    assert index["by_code"]["2C03"] == ["COMPSCI 2C03"]


def test_build_index_includes_dead_courses():
    index = build_index(COURSES, dead_courses=["COMPSCI 9OLD3"])
    assert index["exact"]["COMPSCI9OLD3"] == "COMPSCI 9OLD3"
    assert index["by_code"]["9OLD3"] == ["COMPSCI 9OLD3"]


def test_build_index_skips_malformed_entries():
    # No space -> can't split into prefix/code; must not raise or get indexed.
    index = build_index(["MALFORMED", "COMPSCI 2C03"])
    assert "MALFORMED" not in index["exact"].values()
    assert index["exact"]["COMPSCI2C03"] == "COMPSCI 2C03"


# --- _explicit_prefix ---

def test_explicit_prefix_extracts_uppercase_department():
    assert _explicit_prefix("COMPSCI 2C03") == "COMPSCI"


def test_explicit_prefix_handles_lowercase_input():
    assert _explicit_prefix("compsci 2c03") == "COMPSCI"


def test_explicit_prefix_none_when_bare_code():
    assert _explicit_prefix("2c03") is None


# --- _resolve_one ---

def test_resolve_one_exact_match():
    index = build_index(COURSES)
    assert _resolve_one("COMPSCI 2C03", index) == "COMPSCI 2C03"


def test_resolve_one_exact_match_ignores_spacing_and_case():
    index = build_index(COURSES)
    assert _resolve_one("compsci2c03", index) == "COMPSCI 2C03"


def test_resolve_one_unique_suffix_resolves_without_prefix():
    index = build_index(COURSES)
    assert _resolve_one("2C03", index) == "COMPSCI 2C03"


def test_resolve_one_ambiguous_suffix_with_no_prefix_is_deferred():
    # 2DM3 exists under both COMPSCI and SFWRENG; with no department hint at all this
    # must NOT guess — it's left for normalize_all_reviews' cross-review prefix voting.
    index = build_index(COURSES)
    assert _resolve_one("2DM3", index) is None


def test_resolve_one_ambiguous_suffix_narrowed_by_partial_explicit_prefix():
    index = build_index(COURSES)
    assert _resolve_one("SFWR 2DM3", index) == "SFWRENG 2DM3"


def test_resolve_one_unknown_code_returns_none():
    index = build_index(COURSES)
    assert _resolve_one("COMPSCI 9ZZ9", index) is None


def test_resolve_one_blank_returns_none():
    index = build_index(COURSES)
    assert _resolve_one("", index) is None
    assert _resolve_one("   ", index) is None


# --- normalize_all_reviews ---

def test_normalize_all_reviews_resolves_unambiguous_course(tmp_path):
    index = build_index(COURSES)
    reviews = {"profA": [{"class": "COMPSCI 2C03", "comment": "good"}]}
    result = normalize_all_reviews(reviews, index, tmp_path)
    row = result["profA"][0]
    assert row["course_code"] == "COMPSCI 2C03"
    assert row["review_id"]  # a uuid was assigned


def test_normalize_all_reviews_breaks_ambiguity_by_prefix_frequency(tmp_path):
    # This professor's other reviews establish COMPSCI as their department; the bare,
    # otherwise-ambiguous "2DM3" review should be voted to COMPSCI 2DM3, not SFWRENG.
    index = build_index(COURSES)
    reviews = {
        "profA": [
            {"class": "COMPSCI 2C03", "comment": "a"},
            {"class": "COMPSCI 2C03", "comment": "b"},
            {"class": "2DM3", "comment": "c"},
        ]
    }
    result = normalize_all_reviews(reviews, index, tmp_path)
    codes = {r["comment"]: r["course_code"] for r in result["profA"]}
    assert codes["a"] == codes["b"] == "COMPSCI 2C03"
    assert codes["c"] == "COMPSCI 2DM3"


def test_normalize_all_reviews_stays_unresolved_without_any_bias(tmp_path):
    # No other resolved course for this professor to vote with -> stays None rather
    # than guessing one of the two departments arbitrarily.
    index = build_index(COURSES)
    reviews = {"profB": [{"class": "2DM3", "comment": "only review"}]}
    result = normalize_all_reviews(reviews, index, tmp_path)
    assert result["profB"][0]["course_code"] is None


def test_normalize_all_reviews_writes_artifact_file(tmp_path):
    index = build_index(COURSES)
    reviews = {"profA": [{"class": "COMPSCI 2C03", "comment": "a"}]}
    normalize_all_reviews(reviews, index, tmp_path)
    out = tmp_path / "reviews_enriched.json"
    assert out.exists()
    saved = json.loads(out.read_text())
    assert saved["profA"][0]["course_code"] == "COMPSCI 2C03"
