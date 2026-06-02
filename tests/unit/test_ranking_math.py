import pandas as pd
import pytest

from api.logic import regret, norm, course_score, build_dept_prefix_map, alias_prefixes

ALIASES = {"ibio": ["IBEHS", "IBH"]}


def test_alias_matched_in_raw_query():
    # the model rephrased "ibio" as a (wrong) department, but the literal query wins
    assert alias_prefixes("", "integrative biology", "best ibio prof", ALIASES) == {"IBEHS", "IBH"}


def test_alias_expands_program_abbreviation():
    assert alias_prefixes("IBIO", "ibio", "best ibio prof", ALIASES) == {"IBEHS", "IBH"}


def test_alias_matches_model_field_when_not_in_query():
    assert alias_prefixes("IBIO", "ibio", "best program prof", ALIASES) == {"IBEHS", "IBH"}


def test_unknown_prefix_falls_back_to_literal():
    assert alias_prefixes("COMPSCI", "computer science", "best compsci prof", ALIASES) == {"COMPSCI"}


def test_no_prefix_no_alias_is_empty():
    assert alias_prefixes("", "biology", "best biology prof", ALIASES) == set()


def test_regret_neutral_below_floor():
    # 2 valid (< floor of 3) -> sentinel 0.5, deliberately distinct from this
    # series' real not-retake ratio (0.0), so the test pins the sentinel path.
    s = pd.Series([1, 1])
    assert regret(s, min_retake=3) == 0.5


def test_regret_real_ratio_above_floor():
    s = pd.Series([1, 0, 0, 0])  # 3 of 4 would NOT take again
    assert regret(s, min_retake=3) == pytest.approx(0.75)


def test_regret_ignores_nan():
    s = pd.Series([1, 0, None, None])  # only 2 valid -> below floor
    assert regret(s, min_retake=3) == 0.5


def test_norm_maps_to_unit_range():
    out = norm(pd.Series([2.0, 4.0, 6.0]))
    assert out.iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert out.iloc[-1] == pytest.approx(1.0, abs=1e-6)


def test_norm_handles_constant_column():
    out = norm(pd.Series([3.0, 3.0, 3.0]))  # zero range must not divide by zero
    assert out.abs().max() == pytest.approx(0.0, abs=1e-9)


def test_course_score_orders_hardest_highest():
    stats = pd.DataFrame({
        "avg_difficulty": [5.0, 1.0],   # row 0 harder
        "avg_clarity":    [1.0, 5.0],   # row 0 less clear
        "pct_no_retake":  [0.9, 0.1],   # row 0 more regret
    })
    scores = course_score(stats, difficulty_w=0.5, clarity_w=0.25, regret_w=0.25)
    assert scores.iloc[0] > scores.iloc[1]


def test_build_dept_prefix_map_respects_threshold():
    # COMPSCI: 9 of 10 reviews come from CS profs -> 0.9 > 0.75 -> assigned.
    # MATH: 1 of 2 reviews from math profs -> 0.5 < 0.75 -> not assigned.
    reviews = pd.DataFrame(
        [{"prof_id": "cs", "_prefix": "COMPSCI"}] * 9
        + [{"prof_id": "other", "_prefix": "COMPSCI"}]
        + [{"prof_id": "math", "_prefix": "MATH"}]
        + [{"prof_id": "other", "_prefix": "MATH"}]
    )
    profs = pd.DataFrame([
        {"prof_id": "cs", "department": "Computer Science"},
        {"prof_id": "math", "department": "Mathematics"},
        {"prof_id": "other", "department": "Other"},
    ])
    result = build_dept_prefix_map(reviews, profs, threshold=0.75)
    assert "COMPSCI" in result.get("computer science", set())
    assert "MATH" not in result.get("mathematics", set())
