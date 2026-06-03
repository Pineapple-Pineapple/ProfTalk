from api.logic import expand_partial_code, raw_course_code, raw_course_codes

CODES = {"COMPSCI 2SD3", "COMPSCI 2LC3", "SFWRENG 2DM3", "COMPSCI 2DM3", "MATH 1ZA3",
         "COMPSCI 2C03", "MATH 1A03"}


def test_raw_code_letter_digit_middle():
    # codes like 2C03 / 1A03 (a digit in the middle) must also be extracted
    assert raw_course_code("how hard is 2c03", CODES) == "2C03"
    assert raw_course_code("is MATH 1A03 hard", CODES) == "MATH 1A03"


def test_raw_code_ignores_bare_years():
    assert raw_course_code("what happened in 2024", CODES) == ""


def test_raw_course_codes_extracts_two_for_comparison():
    got = raw_course_codes("is COMPSCI 2C03 harder than COMPSCI 2DM3", CODES)
    assert got == ["COMPSCI 2C03", "COMPSCI 2DM3"]


def test_raw_course_codes_dedupes_and_ignores_non_codes():
    assert raw_course_codes("how is COMPSCI 2LC3 vs COMPSCI 2LC3", CODES) == ["COMPSCI 2LC3"]
    assert raw_course_codes("which prof is best", CODES) == []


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


def test_raw_code_extracts_bare_token():
    # the literal '1za3' must win over an intent model that might mangle it
    assert raw_course_code("is 1za3 hard?", CODES) == "1ZA3"


def test_raw_code_keeps_uppercase_prefix():
    assert raw_course_code("how is COMPSCI 2DM3", CODES) == "COMPSCI 2DM3"


def test_raw_code_ignores_lowercase_words_as_prefix():
    # 'is' / 'hardest' etc. must not be captured as a course prefix
    assert raw_course_code("hardest 2sd3 ever", CODES) == "2SD3"


def test_raw_code_empty_when_no_code_or_unknown():
    assert raw_course_code("who is the best math prof?", CODES) == ""
    assert raw_course_code("what about 9zz9?", CODES) == ""  # well-formed but not a real course
