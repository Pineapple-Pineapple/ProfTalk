"""Coverage for query()'s routing and every _handle_* branch in api/query.py, run
against the REAL vector store, professor/review dataframes, and course catalog — the
only thing mocked out is the Anthropic client, so this costs nothing to run but still
exercises real retrieval and real pandas filtering/ranking logic.

`_extract_intent` is monkeypatched per-test to the intent dict the classifier would be
expected to produce (so routing is tested independently of classifier accuracy — that's
`test_intent_eval.py`'s job). `_synthesize` is monkeypatched to a canned string so no
model call happens; assertions target `kind` / `professors` / routing, not answer text.
"""
import asyncio

import pytest
from dotenv import load_dotenv

load_dotenv()

pytestmark = pytest.mark.handlers

CANNED_ANSWER = "CANNED_ANSWER"


@pytest.fixture(scope="module")
def qm():
    from api import query as qm
    return qm


@pytest.fixture(autouse=True)
def synth_calls(qm, monkeypatch):
    """Applied to every test in this file: synthesis never hits the network. Also
    records each call's (query, context, docs, hint) so tests can inspect what a
    handler would have told the model to say, without needing a real answer."""
    calls: list[dict] = []

    def fake(query, context, docs=None, hint=None):
        calls.append({"query": query, "context": context, "docs": docs, "hint": hint})
        return CANNED_ANSWER

    monkeypatch.setattr(qm, "_synthesize", fake)
    monkeypatch.setattr(qm, "QUERY_MODE", "classic")  # the agent would call the real API
    monkeypatch.setattr(qm._budget, "spend", lambda dollars: None)
    return calls


def _ask(qm, monkeypatch, query: str, intent: dict):
    monkeypatch.setattr(qm, "_extract_intent", lambda q: dict(intent))
    return asyncio.run(qm.query(qm.QueryRequest(query=query)))


# --- off_topic ---

def test_off_topic_short_circuits(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "how do I make cookies", {"kind": "off_topic"})
    assert resp["kind"] == "off_topic"
    assert resp["professors"] == []


def test_off_topic_flipped_by_real_course_code(qm, monkeypatch):
    # Regression: "how hard is compsci 4ml3" — even if the classifier misreads this as
    # off_topic, a real (if reviewless) course code in the text must win and route to a
    # real course lookup instead of the blanket rejection.
    resp = _ask(qm, monkeypatch, "how hard is compsci 4ml3", {"kind": "off_topic"})
    assert resp["kind"] != "off_topic"


def test_compsci_4ml3_resolves_to_the_named_department_not_all_three(qm, monkeypatch):
    # COMPSCI 4ML3 / MATLS 4ML3 / ENGLISH 4ML3 all exist; the department named in the
    # query must disambiguate instead of the bare "4ML3" pulling in all three. COMPSCI
    # 4ML3 has zero reviews in the dataset, so the correct, honest answer names it
    # specifically rather than a bare ambiguous "4ML3" or an unrelated department.
    resp = _ask(qm, monkeypatch, "how hard is compsci 4ml3",
                {"kind": "semantic", "semantic_query": "how hard is compsci 4ml3"})
    assert resp["kind"] == "semantic"
    assert "COMPSCI 4ML3" in resp["answer"]
    assert "MATLS" not in resp["answer"] and "ENGLISH 4ML3" not in resp["answer"]


def test_unresolved_course_code_gives_honest_no_data_answer(qm, monkeypatch):
    # A code-shaped but nonexistent course must not be silently dropped into a generic/
    # misleading semantic fallback — it should come back naming the exact code typed.
    resp = _ask(qm, monkeypatch, "how hard is compsci 9zz9",
                {"kind": "semantic", "semantic_query": "how hard is compsci 9zz9"})
    assert resp["kind"] == "semantic"
    assert "COMPSCI 9ZZ9" in resp["answer"]
    assert resp["professors"] == []


# --- lookup ---

def test_lookup_resolved_course(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who teaches COMPSCI 2C03?",
                {"kind": "lookup", "course_code": "COMPSCI 2C03"})
    assert resp["kind"] == "lookup"
    assert resp["professors"], "expected at least one professor for a populated course"


def test_lookup_unresolved_course(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who teaches compsci 9zz9?",
                {"kind": "lookup", "course_code": "compsci 9zz9"})
    assert resp["kind"] == "lookup"
    assert "COMPSCI 9ZZ9" in resp["answer"]
    assert resp["professors"] == []


# --- semantic: department filter, single prof, disambig ---

def test_semantic_department_filter(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who is patient with struggling students in computer science?",
                {"kind": "semantic", "department": "computer science",
                 "semantic_query": "patient with struggling students"})
    assert resp["kind"] == "semantic"
    assert resp["professors"]


def test_semantic_full_name_resolves_single_prof(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "tell me about Emil Sekerinski",
                {"kind": "semantic", "semantic_query": "tell me about Emil Sekerinski"})
    assert resp["kind"] == "semantic"
    assert resp["professors"]
    assert resp["professors"][0]["name"] == "Emil Sekerinski"


def test_ambiguous_last_name_returns_disambig(qm, monkeypatch):
    # 9 professors named Chen in the real dataset (verified against professors.csv).
    resp = _ask(qm, monkeypatch, "is prof Chen good?",
                {"kind": "disambig", "prof_last_name": "Chen"})
    assert resp["kind"] == "disambig"
    assert len(resp["disambig_options"]) == qm.DISAMBIG_MAX_OPTIONS


def test_year_course_query_no_explicit_code(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who is good for first year computer science?",
                {"kind": "semantic", "department": "computer science", "course_level": 1,
                 "semantic_query": "first year computer science"})
    assert resp["kind"] == "semantic"


# --- comparison: professors, and course-vs-course via keyword regardless of kind ---

def test_professor_comparison(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who is better, Kahl or Sekerinski?",
                {"kind": "comparison", "comparison_profs": ["Kahl", "Sekerinski"]})
    assert resp["kind"] == "comparison"
    assert {p["name"] for p in resp["professors"]} == {"Wolfram Kahl", "Emil Sekerinski"}


def test_course_comparison_detected_from_text_regardless_of_kind(qm, monkeypatch):
    # The model inconsistently labels this "semantic" vs "comparison"; two real course
    # codes plus comparison phrasing must route to course comparison either way.
    resp = _ask(qm, monkeypatch, "is COMPSCI 2C03 harder than COMPSCI 2DM3",
                {"kind": "semantic", "semantic_query": "is COMPSCI 2C03 harder than COMPSCI 2DM3"})
    assert resp["kind"] == "comparison"


# --- ranking: professors (rating/difficulty/count), courses, departments ---

def test_ranking_professors_top_rating(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who has the highest rating in computer science?",
                {"kind": "ranking", "target": "professors", "department": "computer science",
                 "rank_by": "rating", "rank_direction": "top"})
    assert resp["kind"] == "ranking"
    assert resp["professors"]
    ratings = [p["rmp_rating"] for p in resp["professors"]]
    assert ratings == sorted(ratings, reverse=True)


def test_ranking_professors_hardest_markers(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who is the hardest marker in computer science?",
                {"kind": "ranking", "target": "professors", "department": "computer science",
                 "rank_by": "difficulty", "rank_direction": "bottom"})
    assert resp["kind"] == "ranking"
    assert resp["professors"]


def test_ranking_professors_empty_scope_is_graceful(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who is the best professor in underwater basket weaving?",
                {"kind": "ranking", "target": "professors", "department": "underwater basket weaving",
                 "rank_by": "rating", "rank_direction": "top"})
    assert resp["kind"] == "ranking"
    assert resp["professors"] == []


def test_ranking_courses_hardest(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "what are the hardest courses in computer science?",
                {"kind": "ranking", "target": "courses", "department": "computer science",
                 "rank_direction": "bottom"})
    assert resp["kind"] == "ranking"


def test_ranking_departments(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "which department has the best professors?",
                {"kind": "ranking", "target": "departments", "rank_direction": "top"})
    assert resp["kind"] == "ranking"
    assert resp["professors"] == []
    assert resp["answer"] == CANNED_ANSWER


# --- stats ---

@pytest.mark.parametrize("stat", ["avg_rating", "count_profs", "count_courses"])
def test_stats_variants(qm, monkeypatch, stat):
    resp = _ask(qm, monkeypatch, f"stats question ({stat}) about computer science",
                {"kind": "stats", "department": "computer science", "stat": stat})
    assert resp["kind"] == "stats"
    assert resp["professors"] == []


# --- exclude_profs ---

def test_exclude_profs_resolves_canonical_name(qm):
    # "a good CS prof who isn't Kahl" -> exclude_profs=["Kahl"] must resolve to the
    # canonical full name so ranking/semantic handlers can filter it out by exact match.
    names = qm._excluded_names({"exclude_profs": ["Kahl"]})
    assert names == {"Wolfram Kahl"}


def test_ranking_excludes_named_professor(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who is a good CS prof who isn't Sekerinski?",
                {"kind": "ranking", "target": "professors", "department": "computer science",
                 "rank_by": "rating", "rank_direction": "top", "exclude_profs": ["Sekerinski"]})
    assert "Emil Sekerinski" not in {p["name"] for p in resp["professors"]}


# --- ranking: level scope, rank_by=count, min_ratings/min_rating thresholds ---

def test_ranking_professors_level_scoped(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who is good for first year computer science?",
                {"kind": "ranking", "target": "professors", "department": "computer science",
                 "rank_by": "rating", "rank_direction": "top", "course_level": 1})
    assert resp["kind"] == "ranking"
    assert resp["professors"]


def test_ranking_professors_most_reviewed(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who has the most reviews in computer science?",
                {"kind": "ranking", "target": "professors", "department": "computer science",
                 "rank_by": "count", "rank_direction": "top"})
    assert resp["kind"] == "ranking"
    counts = [p["rmp_num_ratings"] for p in resp["professors"]]
    assert counts == sorted(counts, reverse=True)


def test_ranking_min_ratings_threshold(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who's rated highly in computer science with over 100 ratings?",
                {"kind": "ranking", "target": "professors", "department": "computer science",
                 "rank_by": "rating", "rank_direction": "top", "min_ratings": 100})
    assert resp["kind"] == "ranking"
    assert resp["professors"]
    assert all(p["rmp_num_ratings"] >= 100 for p in resp["professors"])


def test_ranking_min_rating_threshold(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who's rated above 4 in computer science?",
                {"kind": "ranking", "target": "professors", "department": "computer science",
                 "rank_by": "rating", "rank_direction": "top", "min_rating": 4.0})
    assert resp["kind"] == "ranking"
    assert resp["professors"]
    assert all(p["rmp_rating"] >= 4.0 for p in resp["professors"])


# --- year-course ranking by difficulty ---

def test_year_course_query_ranked_by_difficulty(qm, monkeypatch):
    resp = _ask(qm, monkeypatch, "who is the hardest marker for first year computer science?",
                {"kind": "semantic", "department": "computer science", "course_level": 1,
                 "semantic_query": "hardest marker first year computer science",
                 "rank_by": "difficulty", "rank_direction": "bottom"})
    assert resp["kind"] == "semantic"


# --- course ranking with a program-abbreviation prefix alias ---

def test_course_ranking_prefix_alias(qm, monkeypatch):
    # "ibio" isn't a real course prefix — settings.yaml maps it to IBEHS. The literal
    # query token must win even though the department field below is deliberately wrong.
    resp = _ask(qm, monkeypatch, "what are the hardest ibio courses?",
                {"kind": "ranking", "target": "courses", "department": "nonexistent department",
                 "rank_direction": "bottom"})
    assert resp["kind"] == "ranking"


# --- comparison: doesn't-teach-the-course note, 3+ names locked to 2-way ---

def test_comparison_flags_professor_who_doesnt_teach_the_course(qm, monkeypatch, synth_calls):
    # Kahl teaches COMPSCI 2LC3; Sekerinski (SFWRENG only) does not — the synthesis
    # hint must warn against recommending Sekerinski specifically for that course.
    resp = _ask(qm, monkeypatch, "who should I take for COMPSCI 2LC3, Kahl or Sekerinski?",
                {"kind": "comparison", "comparison_profs": ["Kahl", "Sekerinski"],
                 "course_code": "COMPSCI 2LC3"})
    assert resp["kind"] == "comparison"
    hint = synth_calls[-1]["hint"]
    assert "IMPORTANT" in hint
    note = hint.split("IMPORTANT", 1)[1]
    assert "Emil Sekerinski" in note and "does NOT have student reviews" in note
    assert "Wolfram Kahl" not in note  # only the non-teaching professor is flagged here


def test_comparison_is_two_way_by_design(qm, monkeypatch):
    # Documented, deliberate limitation (docs/answer-quality-session.md): a 3rd+ name
    # is silently dropped rather than erroring. This locks in that behavior so a future
    # change to it is a conscious decision, not an accidental regression.
    resp = _ask(qm, monkeypatch, "compare Kahl, Janicki, and Sekerinski",
                {"kind": "comparison", "comparison_profs": ["Kahl", "Janicki", "Sekerinski"]})
    assert resp["kind"] == "comparison"
    names = {p["name"] for p in resp["professors"]}
    assert names == {"Wolfram Kahl", "Ryszard Janicki"}
    assert "Sekerinski" not in names


# --- grade-distribution hint ---

def test_course_query_grade_question_prepends_distribution(qm, monkeypatch, synth_calls):
    resp = _ask(qm, monkeypatch, "what grades do people get in COMPSCI 2C03?",
                {"kind": "semantic", "course_code": "COMPSCI 2C03",
                 "semantic_query": "grades in COMPSCI 2C03"})
    assert resp["kind"] == "semantic"
    call = synth_calls[-1]
    assert "Reported grades for COMPSCI 2C03" in call["context"]
    assert call["hint"] == "Summarize the reported grade distribution given at the top of the context."


# --- retired-course flag surfaces when browsing a professor's full history ---

def test_single_prof_context_flags_retired_course(qm, monkeypatch, synth_calls):
    # COMPSCI 2DM3 was renamed/retired (superseded by COMPSCI 2LC3, per courses.csv);
    # Wolfram Kahl has real reviews under both. Browsing him broadly must surface the
    # retired flag embedded in the old course's document, not silently drop it.
    resp = _ask(qm, monkeypatch, "tell me about Wolfram Kahl's teaching style",
                {"kind": "semantic", "semantic_query": "Wolfram Kahl teaching style"})
    assert resp["kind"] == "semantic"
    assert "[RETIRED COURSE" in synth_calls[-1]["context"]


# --- bare ambiguous course code with no department named ---

def test_bare_ambiguous_code_is_not_dropped(qm, monkeypatch):
    # 4ML3 alone (no department in the query) is genuinely ambiguous — real courses
    # COMPSCI 4ML3, MATLS 4ML3, and ENGLISH 4ML3 all match. By design (see
    # logic.expand_partial_code / test_bare_suffix_expands_to_all_matching_codes) all
    # matches are attempted rather than guessing one; this locks in that with no
    # department clue, the query still resolves and answers honestly (no data for any
    # of them) instead of erroring or silently falling through to an unrelated
    # semantic search that hides the fact that a course code was named at all.
    resp = _ask(qm, monkeypatch, "how hard is 4ml3",
                {"kind": "semantic", "semantic_query": "how hard is 4ml3"})
    assert resp["kind"] == "semantic"
    assert "4ML3" in resp["answer"]


def test_bare_ambiguous_code_with_real_data_resolves_to_one_department(qm, monkeypatch):
    # 2LC3 is ALSO genuinely ambiguous in the real catalog (COMPSCI 2LC3, 114 reviews,
    # and LINGUIST 2LC3, 3 reviews) — unlike the 4ML3 case above, both sides actually
    # have data. Which department's content wins depends on course_codes' (a Python
    # set) iteration order, which this test doesn't pin down — the contract being
    # locked in here is just that a real, well-reviewed course is still found and
    # answered, not silently lost because the code was ambiguous.
    resp = _ask(qm, monkeypatch, "how hard is 2lc3",
                {"kind": "semantic", "semantic_query": "how hard is 2lc3"})
    assert resp["kind"] == "semantic"
    assert resp["professors"]
