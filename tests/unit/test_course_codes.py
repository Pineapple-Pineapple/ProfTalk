from api.logic import expand_partial_code, raw_course_code, raw_course_codes

CODES = {"COMPSCI 2SD3", "COMPSCI 2LC3", "SFWRENG 2DM3", "COMPSCI 2DM3", "MATH 1ZA3",
         "COMPSCI 2C03", "MATH 1A03"}

# COMPSCI 4ML3 / MATLS 4ML3 / ENGLISH 4ML3 all real McMaster courses sharing one bare
# suffix (mirrors the actual catalog) — used to test that a lowercase-typed prefix
# still disambiguates instead of being silently dropped.
AMBIGUOUS_CODES = CODES | {"COMPSCI 4ML3", "MATLS 4ML3", "ENGLISH 4ML3"}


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


def test_raw_course_codes_lowercase_prefix_disambiguates():
    # Same lowercase-prefix bug applies to the plural extractor used for
    # course-vs-course comparison detection.
    got = raw_course_codes("is compsci 4ml3 harder than matls 4ml3", AMBIGUOUS_CODES)
    assert got == ["COMPSCI 4ML3", "MATLS 4ML3"]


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
    # 'is' / 'hardest' etc. must not be captured as a course prefix: neither is a real
    # course-code prefix in CODES, so they're rejected even though they're letters.
    assert raw_course_code("hardest 2sd3 ever", CODES) == "2SD3"


def test_raw_code_lowercase_prefix_is_captured_when_valid():
    # Most users type department prefixes lowercase. A prefix is only dropped when it
    # ISN'T a real prefix (see test above) — a real one like "compsci" must be kept
    # regardless of case, or the code silently loses its disambiguating department.
    assert raw_course_code("how is compsci 2dm3", CODES) == "COMPSCI 2DM3"


def test_raw_code_lowercase_prefix_disambiguates_ambiguous_code():
    # Regression for "how hard is compsci 4ml3": 4ML3 alone is ambiguous across
    # COMPSCI/MATLS/ENGLISH. Losing the lowercase "compsci" prefix used to silently
    # widen the match to all three; it must resolve to the one department named.
    assert raw_course_code("how hard is compsci 4ml3", AMBIGUOUS_CODES) == "COMPSCI 4ML3"
    assert raw_course_code("how hard is matls 4ml3", AMBIGUOUS_CODES) == "MATLS 4ML3"


def test_raw_code_empty_when_no_code_present():
    assert raw_course_code("who is the best math prof?", CODES) == ""


def test_raw_code_unresolved_is_tagged_not_nulled():
    # A well-formed, code-shaped token that matches no real course must NOT be
    # silently discarded (that hides from callers that the user named a course at
    # all, and pushes the query into a generic/misleading semantic fallback). It
    # comes back as-is so callers can give an honest "no data for X" answer.
    assert raw_course_code("what about 9zz9?", CODES) == "9ZZ9"
    assert raw_course_code("what about compsci 9zz9?", CODES) == "COMPSCI 9ZZ9"
