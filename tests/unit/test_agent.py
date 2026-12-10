"""Unit coverage for api/agent.py: the read-only SQL guard, the derived tables, and the tool loop
(driven by a fake client, so no API calls)."""
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from api.agent import Agent, SQLRejected, build_database, check_sql, run_sql

PROFS = pd.DataFrame([
    # Ada: only SFWRENG; Bob: SFWRENG + COMPSCI; Cy has a duplicate profile merged away (id c2)
    {"prof_id": "a", "first_name": "Ada", "last_name": "Lovelace", "department": "Computing",
     "rmp_avg_rating": 2.0, "rmp_avg_difficulty": 4.8, "rmp_num_ratings": 30},
    {"prof_id": "b", "first_name": "Bob", "last_name": "Builder", "department": "Computing",
     "rmp_avg_rating": 4.0, "rmp_avg_difficulty": 4.9, "rmp_num_ratings": 40},
    {"prof_id": "c", "first_name": "Cy", "last_name": "Borg", "department": "Math",
     "rmp_avg_rating": 3.0, "rmp_avg_difficulty": 3.0, "rmp_num_ratings": 25},
])
PROFS_RAW = pd.concat([PROFS, pd.DataFrame([{"prof_id": "c2", "first_name": "Cy", "last_name": "Borg",
                                              "department": "Stats", "rmp_avg_rating": 3.0,
                                              "rmp_avg_difficulty": 3.0, "rmp_num_ratings": 2}])])
NOW = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S +0000 UTC")
REVIEWS = pd.DataFrame([
    {"review_id": "1", "prof_id": "a", "course_code": "SFWRENG 2AA4", "date": NOW, "comment": "hard",
     "clarity_rating": 2, "helpfulness_rating": 2, "difficulty_rating": 5, "would_take_again": 0.0},
    {"review_id": "2", "prof_id": "a", "course_code": "SFWRENG 3BB4", "date": NOW, "comment": "hard",
     "clarity_rating": 2, "helpfulness_rating": 2, "difficulty_rating": 5, "would_take_again": None},
    {"review_id": "3", "prof_id": "b", "course_code": "SFWRENG 2AA4", "date": NOW, "comment": "ok",
     "clarity_rating": 4, "helpfulness_rating": 4, "difficulty_rating": 5, "would_take_again": 1.0},
    {"review_id": "4", "prof_id": "b", "course_code": "COMPSCI 1MD3", "date": NOW, "comment": "ok",
     "clarity_rating": 4, "helpfulness_rating": 4, "difficulty_rating": 4, "would_take_again": 1.0},
    {"review_id": "5", "prof_id": "c2", "course_code": "MATH 1ZA3", "date": NOW, "comment": "fine",
     "clarity_rating": 3, "helpfulness_rating": 3, "difficulty_rating": 3, "would_take_again": 1.0},
    {"review_id": "6", "prof_id": "c", "course_code": None, "date": "2010-01-01 00:00:00 +0000 UTC",
     "comment": "old", "clarity_rating": 3, "helpfulness_rating": 3, "difficulty_rating": 3,
     "would_take_again": None},
])
COURSES = pd.DataFrame([{"course_code": c, "title": c} for c in
                        ["SFWRENG 2AA4", "SFWRENG 3BB4", "COMPSCI 1MD3", "MATH 1ZA3"]])


@pytest.fixture(scope="module")
def con():
    return build_database(PROFS, PROFS_RAW, REVIEWS, COURSES, recency_years=5)


# --- SQL guard ---

@pytest.mark.parametrize("sql", ["DROP TABLE reviews", "DELETE FROM reviews", "CREATE TABLE x AS SELECT 1",
                                 "SELECT 1; DROP TABLE reviews", "INSERT INTO reviews VALUES (1)",
                                 "SET enable_external_access = true", "ATTACH 'x.db'", "COPY reviews TO 'x.csv'"])
def test_guard_rejects_writes_and_multiple_statements(sql):
    with pytest.raises(SQLRejected):
        check_sql(sql)


def test_guard_allows_select_and_cte():
    assert check_sql("SELECT 1;") == "SELECT 1"
    check_sql("WITH t AS (SELECT 1 AS x) SELECT x FROM t")


def test_no_file_access_even_through_select(con):
    import duckdb
    with pytest.raises(duckdb.Error):
        run_sql(con, "SELECT * FROM read_csv('/etc/passwd')")


def test_run_sql_caps_rows(con):
    out = run_sql(con, "SELECT * FROM range(200)")
    assert "first 50 rows shown" in out and out.count("\n") == 51


# --- derived tables ---

def test_only_prefix_share_identifies_single_prefix_profs(con):
    out = run_sql(con, "SELECT prof_id FROM prof_prefix_stats WHERE course_prefix = 'SFWRENG' "
                       "AND share_of_recent_reviews = 1 ORDER BY prof_id")
    assert out.splitlines()[1:-1] == ["a"]  # Bob also teaches COMPSCI


def test_reviews_of_merged_duplicate_follow_kept_profile(con):
    assert "c | MATH 1ZA3" in run_sql(con, "SELECT prof_id, course_code FROM prof_course_stats WHERE course_prefix='MATH'")
    assert "c2" not in run_sql(con, "SELECT DISTINCT prof_id FROM reviews")


def test_recency_and_would_take_again(con):
    out = run_sql(con, "SELECT review_id, is_recent, would_take_again FROM reviews ORDER BY review_id")
    rows = out.splitlines()[1:-1]
    assert rows[0] == "1 | True | False" and rows[1] == "2 | True | NULL" and rows[5] == "6 | False | NULL"


# --- tool loop ---

def _resp(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks),
              usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0))


class FakeClient:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []
        self.messages = NS(create=self._create)
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        return self.responses.pop(0)


def make_agent(con, responses):
    return Agent(con=con, store=None, rerank=None, professors=PROFS, resolve_name=lambda f, l: {"kind": "none"},
                 client=FakeClient(responses), fallbacks=False)


def test_loop_runs_tools_and_returns_answer(con):
    sql = "SELECT name FROM professors JOIN prof_prefix_stats USING (prof_id) WHERE share_of_recent_reviews = 1"
    agent = make_agent(con, [
        _resp("tool_use", NS(type="tool_use", id="t1", name="run_sql", input={"sql": sql})),
        _resp("end_turn", NS(type="text", text="**Ada Lovelace** is the hardest SFWRENG-only prof.")),
    ])
    r = agent.answer("hardest software engineering only prof")
    assert "Ada Lovelace" in r.answer
    assert r.professors[0]["name"] == "Ada Lovelace" and r.usage["requests"] == 2
    tool_result = agent.client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and "Ada Lovelace" in tool_result["content"] and not tool_result["is_error"]


def test_rejected_sql_goes_back_to_model_as_error(con):
    agent = make_agent(con, [
        _resp("tool_use", NS(type="tool_use", id="t1", name="run_sql", input={"sql": "DROP TABLE reviews"})),
        _resp("end_turn", NS(type="text", text="done")),
    ])
    r = agent.answer("q")
    res = agent.client.requests[1]["messages"][-1]["content"][0]
    assert res["is_error"] and r.tool_calls[0]["error"]
    assert "Ada" in run_sql(con, "SELECT name FROM professors")  # table still there


def test_loop_stops_after_max_rounds(con):
    from api import agent as agent_mod
    call = NS(type="tool_use", id="t", name="run_sql", input={"sql": "SELECT 1"})
    agent = make_agent(con, [_resp("tool_use", call)] * (agent_mod.MAX_TOOL_ROUNDS + 1))
    r = agent.answer("q")
    assert r.usage["requests"] == agent_mod.MAX_TOOL_ROUNDS + 1 and r.answer  # falls back to a message
