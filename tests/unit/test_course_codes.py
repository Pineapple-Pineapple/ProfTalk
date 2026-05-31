from api.logic import expand_partial_code

CODES = {"COMPSCI 2SD3", "COMPSCI 2LC3", "SFWRENG 2DM3", "COMPSCI 2DM3", "MATH 1ZA3"}


def test_exact_code_returns_itself():
    assert expand_partial_code("COMPSCI 2SD3", CODES) == ["COMPSCI 2SD3"]


def test_spacing_insensitive_exact_match():
    assert expand_partial_code("compsci2sd3", CODES) == ["COMPSCI 2SD3"]


def test_bare_suffix_expands_to_all_matching_codes():
    # "2DM3" exists under two prefixes -> both returned
    assert set(expand_partial_code("2DM3", CODES)) == {"SFWRENG 2DM3", "COMPSCI 2DM3"}


def test_wrong_prefix_is_stripped_to_numeric_suffix():
    # Haiku guessed the wrong department; the numeric suffix still resolves.
    assert expand_partial_code("PHYSICS 2SD3", CODES) == ["COMPSCI 2SD3"]


def test_unknown_code_returns_empty():
    assert expand_partial_code("BASKETWEAVING 9ZZ9", CODES) == []
