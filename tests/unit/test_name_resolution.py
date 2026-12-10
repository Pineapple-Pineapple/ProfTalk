import pandas as pd
import pytest

from api.logic import resolve_prof_name, disambig_response, merge_duplicate_profs


def _profs(rows):
    return pd.DataFrame(rows)


def _full_map(df):
    return {f"{r['first_name']} {r['last_name']}".lower(): r for _, r in df.iterrows()}


EMPTY_REVIEWS = pd.DataFrame(columns=["prof_id", "course_code", "_prefix"])

SINGLE = _profs([
    {"prof_id": "1", "first_name": "Ada", "last_name": "Jones",
     "department": "Computer Science", "rmp_avg_rating": 4.0, "rmp_num_ratings": 10},
])

TWO_SMITHS = _profs([
    {"prof_id": "1", "first_name": "Anna", "last_name": "Smith",
     "department": "Math", "rmp_avg_rating": 3.0, "rmp_num_ratings": 8},
    {"prof_id": "2", "first_name": "Ben", "last_name": "Smith",
     "department": "Physics", "rmp_avg_rating": 4.5, "rmp_num_ratings": 20},
])


def test_unique_last_name_returns_row():
    row = resolve_prof_name("Jones", SINGLE, _full_map(SINGLE), EMPTY_REVIEWS, 5)
    assert isinstance(row, pd.Series)
    assert row["prof_id"] == "1"


def test_full_name_match_returns_row():
    row = resolve_prof_name("Ada Jones", SINGLE, _full_map(SINGLE), EMPTY_REVIEWS, 5)
    assert isinstance(row, pd.Series)
    assert row["prof_id"] == "1"


def test_ambiguous_last_name_returns_disambig():
    result = resolve_prof_name("Smith", TWO_SMITHS, _full_map(TWO_SMITHS), EMPTY_REVIEWS, 5)
    assert isinstance(result, dict)
    assert result["kind"] == "disambig"
    assert len(result["disambig_options"]) == 2


def test_no_match_returns_error():
    result = resolve_prof_name("Nobody", SINGLE, _full_map(SINGLE), EMPTY_REVIEWS, 5)
    assert isinstance(result, dict)
    assert result["kind"] == "error"


def test_ambiguous_last_name_broken_by_course():
    reviews = pd.DataFrame([
        {"prof_id": "2", "course_code": "PHYSICS 1A03", "_prefix": "PHYSICS"},
    ])
    row = resolve_prof_name("Smith", TWO_SMITHS, _full_map(TWO_SMITHS), reviews, 5,
                            course_code="PHYSICS 1A03")
    assert isinstance(row, pd.Series)
    assert row["prof_id"] == "2"


def test_ambiguous_last_name_broken_by_course_prefix_fallback():
    # Neither Smith has a review for this EXACT course code, but only one teaches
    # anything under its prefix — the narrowing should fall back to the prefix.
    reviews = pd.DataFrame([
        {"prof_id": "2", "course_code": "PHYSICS 3X03", "_prefix": "PHYSICS"},
    ])
    row = resolve_prof_name("Smith", TWO_SMITHS, _full_map(TWO_SMITHS), reviews, 5,
                            course_code="PHYSICS 9Z99")
    assert isinstance(row, pd.Series)
    assert row["prof_id"] == "2"


def test_disambig_caps_options():
    many = _profs([
        {"prof_id": str(i), "first_name": f"P{i}", "last_name": "Lee",
         "department": "X", "rmp_avg_rating": 3.0, "rmp_num_ratings": i}
        for i in range(9)
    ])
    result = disambig_response("lee", many, max_options=5)
    assert len(result["disambig_options"]) == 5
    assert "9 professors" in result["answer"]


def test_merge_duplicate_profs_weight_averages():
    df = _profs([
        {"prof_id": "a", "first_name": "Sam", "last_name": "Scott",
         "department": "CS", "rmp_avg_rating": 4.0, "rmp_avg_difficulty": 2.0,
         "rmp_pct_would_take_again": 80.0, "avg_clarity": 4.0, "avg_helpfulness": 4.0,
         "rmp_num_ratings": 10},
        {"prof_id": "b", "first_name": "Sam", "last_name": "Scott",
         "department": "Math", "rmp_avg_rating": 2.0, "rmp_avg_difficulty": 4.0,
         "rmp_pct_would_take_again": 40.0, "avg_clarity": 2.0, "avg_helpfulness": 2.0,
         "rmp_num_ratings": 30},
    ])
    merged = merge_duplicate_profs(df)
    assert len(merged) == 1
    row = merged.iloc[0]
    assert row["rmp_num_ratings"] == 40
    # weighted: (4*10 + 2*30) / 40 = 2.5
    assert row["rmp_avg_rating"] == pytest.approx(2.5)
    # dominant profile (more ratings) keeps its department/prof_id
    assert row["department"] == "Math"
    assert row["prof_id"] == "b"
