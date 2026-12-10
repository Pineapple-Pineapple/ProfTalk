"""Tool-using agent for open-ended questions: SQL over the ratings tables + RAG over review text.

The classic pipeline (api/query.py) maps every question onto ~20 fixed intent fields, so anything
those fields can't express ("hardest software-engineering-ONLY prof", "harder than the department
average", "profs whose ratings dropped since 2022") is silently simplified. Here Claude instead gets:

  run_sql(sql)            read-only DuckDB over professors / reviews / courses + derived stats views
  search_reviews(query)   hybrid (BM25 + embedding) search over review chunks, reranked
  find_professor(name)    fuzzy name resolution (nicknames, misspellings), reusing api.logic

and loops (Messages API, manual tool loop) until it can answer. Data is loaded once per process.
"""

from __future__ import annotations

import datetime
import json
import logging
import threading
import time
from dataclasses import dataclass, field

import anthropic
import duckdb
import pandas as pd

log = logging.getLogger("proftalk.agent")

MAX_ROWS = 50          # rows returned to the model per query
MAX_CELL = 300         # chars per cell
SQL_TIMEOUT_S = 5.0
MAX_TOOL_ROUNDS = 8
SEARCH_MAX_K = 8
SEARCH_CHUNK_CHARS = 1500


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------

SCHEMA_DOC = """\
Tables (DuckDB SQL; read-only; one SELECT/WITH statement per call):

professors(prof_id, name, first_name, last_name, department,
           rmp_rating          -- RateMyProfessors overall quality, 1-5 (higher = better)
           rmp_difficulty      -- RMP difficulty, 1-5 (higher = HARDER)
           rmp_num_ratings, pct_would_take_again (0-100, may be NULL),
           avg_clarity, avg_helpfulness, pct_mandatory_attendance, num_unique_courses)
  -- one row per professor (cross-department duplicate profiles already merged)

reviews(review_id, prof_id, course_code, course_prefix, course_level, date (TIMESTAMP),
        comment, clarity_rating, helpfulness_rating, quality_rating, difficulty_rating (1-5, higher = harder),
        would_take_again (TRUE/FALSE/NULL), grade, attendance_mandatory, rating_tags,
        thumbs_up_total, thumbs_down_total, is_recent (within the recency window))
  -- one row per student review; course_code is canonical, e.g. 'SFWRENG 2AA4'; NULL if unresolved

courses(course_code, course_prefix, course_level, title, units, description, prerequisites,
        antirequisites, has_reviews)
  -- the current McMaster calendar; a reviewed course_code missing here is retired

prof_course_stats(prof_id, course_code, course_prefix, course_level, n_reviews, n_recent_reviews,
                  avg_difficulty, avg_quality, pct_would_take_again, first_review, last_review)
  -- per professor per course, computed from reviews

prof_prefix_stats(prof_id, course_prefix, n_reviews, n_recent_reviews, share_of_reviews,
                  share_of_recent_reviews, avg_difficulty, avg_quality)
  -- per professor per course prefix; share_* = fraction of that professor's (recent) reviews
     with a resolved course_code that are in this prefix. share_of_recent_reviews = 1.0 means
     the professor recently taught ONLY that prefix.

Common prefixes: SFWRENG (software engineering), COMPSCI (computer science), COMPENG (computer
engineering), ELECENG, MECHENG, CHEMENG, CIVENG, ENGINEER (first-year engineering), MATH, STATS,
PHYSICS, CHEM, BIOLOGY, PSYCH, ECON, COMMERCE (business), HTHSCI (health sciences), LIFESCI.
List them with: SELECT course_prefix, COUNT(*) FROM courses GROUP BY 1 ORDER BY 2 DESC.
"""


def build_database(professors: pd.DataFrame, professors_raw: pd.DataFrame, reviews: pd.DataFrame,
                   courses: pd.DataFrame, recency_years: int) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with the tables in SCHEMA_DOC. `professors` is the merged table the app
    uses; `professors_raw` (unmerged) lets reviews of a merged-away duplicate profile follow it."""
    profs = professors.copy()
    profs["prof_id"] = profs["prof_id"].astype(str)
    profs["name"] = profs["first_name"].str.strip() + " " + profs["last_name"].str.strip()
    profs = profs.rename(columns={"rmp_avg_rating": "rmp_rating", "rmp_avg_difficulty": "rmp_difficulty",
                                  "rmp_pct_would_take_again": "pct_would_take_again"})
    keep = ["prof_id", "name", "first_name", "last_name", "department", "rmp_rating", "rmp_difficulty",
            "rmp_num_ratings", "pct_would_take_again", "avg_clarity", "avg_helpfulness",
            "pct_mandatory_attendance", "num_unique_courses"]
    profs = profs[[c for c in keep if c in profs.columns]]

    # reviews of merged-away duplicates -> the kept prof_id (matched by full name)
    raw = professors_raw.copy()
    raw["prof_id"] = raw["prof_id"].astype(str)
    raw["name"] = raw["first_name"].str.strip() + " " + raw["last_name"].str.strip()
    kept_by_name = dict(zip(profs["name"], profs["prof_id"]))
    remap = {pid: kept_by_name[n] for pid, n in zip(raw["prof_id"], raw["name"])
             if n in kept_by_name and kept_by_name[n] != pid}

    rv = reviews.copy()
    rv["prof_id"] = rv["prof_id"].astype(str).replace(remap)
    rv = rv[rv["prof_id"].isin(set(profs["prof_id"]))]
    rv["date"] = pd.to_datetime(rv["date"].astype(str).str.replace(" UTC", "", regex=False),
                                errors="coerce", utc=True).dt.tz_localize(None)
    rv["course_prefix"] = rv["course_code"].str.split().str[0]
    rv["course_level"] = pd.to_numeric(rv["course_code"].str.extract(r"\s(\d)", expand=False), errors="coerce")
    rv["quality_rating"] = (rv["clarity_rating"] + rv["helpfulness_rating"]) / 2
    wta = rv["would_take_again"]
    rv["would_take_again"] = wta.map({1: True, 1.0: True, 0: False, 0.0: False, True: True, False: False})
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=recency_years)
    rv["is_recent"] = rv["date"] >= cutoff
    rv_cols = ["review_id", "prof_id", "course_code", "course_prefix", "course_level", "date", "comment",
               "clarity_rating", "helpfulness_rating", "quality_rating", "difficulty_rating", "would_take_again",
               "grade", "attendance_mandatory", "rating_tags", "thumbs_up_total", "thumbs_down_total", "is_recent"]
    rv = rv[[c for c in rv_cols if c in rv.columns]]

    cs = courses.copy()
    cs["course_prefix"] = cs["course_code"].str.split().str[0]
    cs["course_level"] = pd.to_numeric(cs["course_code"].str.extract(r"\s(\d)", expand=False), errors="coerce")
    cs = cs[[c for c in ["course_code", "course_prefix", "course_level", "title", "units", "description",
                         "prerequisites", "antirequisites", "has_reviews"] if c in cs.columns]]

    con = duckdb.connect(":memory:")
    con.register("_p", profs)
    con.register("_r", rv)
    con.register("_c", cs)
    con.execute("CREATE TABLE professors AS SELECT * FROM _p")
    con.execute("CREATE TABLE reviews AS SELECT * FROM _r")
    con.execute("CREATE TABLE courses AS SELECT * FROM _c")
    for t in ("_p", "_r", "_c"):
        con.unregister(t)
    con.execute("""
        CREATE TABLE prof_course_stats AS
        SELECT prof_id, course_code, any_value(course_prefix) AS course_prefix,
               any_value(course_level) AS course_level,
               COUNT(*) AS n_reviews, COUNT(*) FILTER (WHERE is_recent) AS n_recent_reviews,
               AVG(difficulty_rating) AS avg_difficulty, AVG(quality_rating) AS avg_quality,
               100 * AVG(CASE WHEN would_take_again THEN 1.0 WHEN NOT would_take_again THEN 0.0 END)
                   AS pct_would_take_again,
               MIN(date) AS first_review, MAX(date) AS last_review
        FROM reviews WHERE course_code IS NOT NULL GROUP BY prof_id, course_code""")
    con.execute("""
        CREATE TABLE prof_prefix_stats AS
        WITH p AS (
            SELECT prof_id, course_prefix, COUNT(*) AS n_reviews,
                   COUNT(*) FILTER (WHERE is_recent) AS n_recent_reviews,
                   AVG(difficulty_rating) AS avg_difficulty, AVG(quality_rating) AS avg_quality
            FROM reviews WHERE course_code IS NOT NULL GROUP BY prof_id, course_prefix)
        SELECT *, n_reviews / SUM(n_reviews) OVER (PARTITION BY prof_id) AS share_of_reviews,
               CASE WHEN SUM(n_recent_reviews) OVER (PARTITION BY prof_id) > 0
                    THEN n_recent_reviews / SUM(n_recent_reviews) OVER (PARTITION BY prof_id) END
                   AS share_of_recent_reviews
        FROM p""")
    # no file/network access, and settings can't be changed back by a query
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


class SQLRejected(ValueError):
    pass


def check_sql(sql: str) -> str:
    """Allow exactly one read-only statement (SELECT / WITH ... SELECT)."""
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        raise SQLRejected("empty query")
    try:
        stmts = duckdb.extract_statements(sql)
    except duckdb.Error as e:
        raise SQLRejected(f"could not parse SQL: {e}") from None
    if len(stmts) != 1:
        raise SQLRejected("send exactly one statement per call")
    if stmts[0].type != duckdb.StatementType.SELECT:
        raise SQLRejected(f"only SELECT queries are allowed (got {stmts[0].type.name})")
    return sql


def run_sql(con: duckdb.DuckDBPyConnection, sql: str, timeout_s: float = SQL_TIMEOUT_S) -> str:
    sql = check_sql(sql)
    cur = con.cursor()
    timer = threading.Timer(timeout_s, cur.interrupt)
    timer.start()
    try:
        rel = cur.execute(sql)
        cols = [d[0] for d in rel.description]
        rows = rel.fetchmany(MAX_ROWS + 1)
    finally:
        timer.cancel()
        cur.close()
    more = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]

    def fmt(v):
        if v is None:
            return "NULL"
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
        s = str(v).replace("\n", " ")
        return s if len(s) <= MAX_CELL else s[:MAX_CELL] + "…"

    lines = [" | ".join(cols)] + [" | ".join(fmt(v) for v in r) for r in rows]
    tail = f"\n(first {MAX_ROWS} rows shown; add ORDER BY/LIMIT or aggregate)" if more else f"\n({len(rows)} rows)"
    return "\n".join(lines) + tail


# ----------------------------------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------------------------------

TOOLS = [
    {
        "name": "run_sql",
        "description": "Run one read-only DuckDB SELECT over the ratings tables (schema in the system "
                       "prompt). Returns at most 50 rows as a pipe-separated table. Use it for anything "
                       "numeric: rankings, filters, averages, counts, comparisons, trends over time.",
        "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}},
                         "required": ["sql"], "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "search_reviews",
        "description": "Search student review text (keyword + semantic, reranked) and return the most "
                       "relevant review excerpts with professor, course and date. Use it for qualitative "
                       "questions (teaching style, workload, exams, fairness) and to back up a numeric "
                       "answer with what students actually said. Optionally restrict to professors "
                       "(prof_ids from SQL) or one course_code.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "what to look for, in plain words"},
                "prof_ids": {"type": "array", "items": {"type": "string"},
                             "description": "only these professors (optional, max 10)"},
                "course_code": {"type": "string", "description": "only this course, e.g. 'SFWRENG 2AA4' (optional)"},
                "k": {"type": "integer", "description": "number of excerpts, 1-8 (default 4)"},
            },
            "required": ["query"], "additionalProperties": False,
        },
    },
    {
        "name": "find_professor",
        "description": "Resolve a professor name as a student typed it (nicknames, misspellings, last "
                       "name only) to prof_id(s). Use before SQL when a question names a professor.",
        "input_schema": {"type": "object", "properties": {"name": {"type": "string"}},
                         "required": ["name"], "additionalProperties": False},
        "strict": True,
    },
]

SYSTEM_TEMPLATE = """\
You answer questions about McMaster University professors and courses for students, using \
RateMyProfessors data through the tools below. Today is {today}.

{schema}
How to work:
- Numbers come from run_sql; what students say comes from search_reviews. Most good answers use \
both: find the professors with SQL, then quote or summarize what reviews say about them.
- Rankings: require at least {min_reviews} ratings (rmp_num_ratings) unless the user asks \
otherwise, and say so. "Teaches X" / "currently" means recent reviews (is_recent, last \
{recency_years} years) in that course or prefix.
- Department questions: define membership by the courses a professor teaches (course_prefix in \
reviews / prof_prefix_stats), not the free-text RMP department label.
- When a word is ambiguous ("only", "hardest", "recently", "best"), pick the most reasonable \
reading, state it in one short clause in the answer, and answer that.
- If a query returns nothing, relax or fix it rather than giving up; if the data can't answer the \
question, say what it can answer instead.
- Off-topic questions (not about McMaster professors/courses): reply that you only answer those.

Answer format: direct, under {max_words} words, markdown allowed. Name professors exactly as in \
the data and always name specific course codes. Include the key numbers (rating, difficulty, \
number of ratings). Many reviews are sarcastic; trust the numbers. Don't mention SQL, tools or \
tables. Don't say "based on the data".
"""


@dataclass
class AgentResult:
    answer: str
    professors: list[dict]
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0


class Agent:
    def __init__(self, *, con, store, rerank, professors: pd.DataFrame, resolve_name, client=None,
                 model: str = "claude-opus-5-5", effort: str = "medium", min_reviews: int = 20,
                 recency_years: int = 5, max_words: int = 180, fallbacks: bool = True):
        self.con, self.store, self.rerank, self.resolve_name = con, store, rerank, resolve_name
        self.client = client or anthropic.Anthropic()
        # Haiku has no server-side fallback, so the beta is only requested for the larger models
        self.model, self.effort = model, effort
        self.fallbacks = fallbacks and not model.startswith("claude-haiku")
        self.profs = professors.assign(prof_id=professors["prof_id"].astype(str))
        self.profs = self.profs.assign(name=self.profs["first_name"].str.strip() + " " + self.profs["last_name"].str.strip())
        self.min_reviews, self.recency_years, self.max_words = min_reviews, recency_years, max_words

    # -- tools ----------------------------------------------------------------------------------

    def _search_reviews(self, query: str, prof_ids=None, course_code=None, k=4) -> str:
        k = max(1, min(int(k or 4), SEARCH_MAX_K))
        clauses = []
        if prof_ids:
            clauses.append({"prof_id": {"$in": [str(p) for p in prof_ids][:10]}})
        if course_code:
            clauses.append({"course_code": {"$eq": course_code.strip().upper()}})
        flt = None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}
        docs = self.store.similarity_search(query, k=max(20, 3 * k), filter=flt) if flt else \
            self.store.similarity_search(query, k=max(20, 3 * k))
        if not docs:
            return "No matching reviews."
        docs = self.rerank(query, docs, k)
        out = []
        for d in docs:
            m = d.metadata
            head = f"[{m.get('name', '?')} | prof_id {m.get('prof_id', '?')} | {m.get('aspect', '')}" + \
                   (f" | {m['course_code']}" if m.get("course_code") else "") + "]"
            text = d.page_content
            out.append(head + "\n" + (text if len(text) <= SEARCH_CHUNK_CHARS else text[:SEARCH_CHUNK_CHARS] + "…"))
        return "\n\n---\n\n".join(out)

    def _find_professor(self, name: str) -> str:
        parts = name.strip().split()
        first, last = (parts[0], " ".join(parts[1:])) if len(parts) > 1 else (None, parts[0] if parts else "")
        r = self.resolve_name(first, last)
        if r["kind"] == "single":
            rows = pd.DataFrame([r["row"]])
        elif r["kind"] == "disambig":
            names = [o.get("name") for o in r["response"].get("options", [])]
            rows = self.profs[self.profs["name"].isin(names)]
        else:
            q = name.strip().lower()
            rows = self.profs[self.profs["name"].str.lower().str.contains(q, regex=False)]
        if rows.empty:
            return f"No professor found matching '{name}'."
        rows = rows.assign(prof_id=rows["prof_id"].astype(str))
        rows = rows.merge(self.profs[["prof_id", "name"]], on="prof_id", how="left", suffixes=("_x", ""))
        cols = [c for c in ["prof_id", "name", "department", "rmp_avg_rating", "rmp_avg_difficulty",
                            "rmp_num_ratings"] if c in rows.columns]
        return rows[cols].head(10).to_csv(index=False)

    def _run_tool(self, name: str, args: dict) -> tuple[str, bool]:
        try:
            if name == "run_sql":
                return run_sql(self.con, args["sql"]), False
            if name == "search_reviews":
                return self._search_reviews(**args), False
            if name == "find_professor":
                return self._find_professor(args["name"]), False
            return f"Unknown tool {name}", True
        except SQLRejected as e:
            return f"Rejected: {e}", True
        except duckdb.Error as e:
            return f"SQL error: {e}", True
        except Exception as e:  # a tool failure goes back to the model, never crashes the request
            log.exception("tool %s failed", name)
            return f"Tool error: {type(e).__name__}: {e}", True

    # -- loop -----------------------------------------------------------------------------------

    def _system(self) -> list[dict]:
        text = SYSTEM_TEMPLATE.format(today=datetime.date.today().strftime("%B %d, %Y"), schema=SCHEMA_DOC,
                                      min_reviews=self.min_reviews, recency_years=self.recency_years,
                                      max_words=self.max_words)
        return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]

    def _create(self, messages):
        kwargs = dict(model=self.model, max_tokens=16000, system=self._system(), tools=TOOLS,
                      messages=messages, output_config={"effort": self.effort})
        if self.fallbacks:
            # server-side refusal fallback: if this model declines, the API reruns on a fallback model
            return self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                    extra_body={"fallbacks": "default"}, **kwargs)
        return self.client.messages.create(**kwargs)

    def answer(self, question: str) -> AgentResult:
        t0 = time.time()
        messages = [{"role": "user", "content": question}]
        calls, usage = [], {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0, "requests": 0}
        response = None
        for _ in range(MAX_TOOL_ROUNDS + 1):
            response = self._create(messages)
            usage["requests"] += 1
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[k] += getattr(response.usage, k, 0) or 0
            if response.stop_reason == "refusal":
                break
            if response.stop_reason == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                continue
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                break
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for b in tool_uses:
                out, is_err = self._run_tool(b.name, dict(b.input))
                calls.append({"tool": b.name, "input": dict(b.input), "error": is_err, "output_chars": len(out)})
                log.info("agent tool %s %s -> %d chars%s", b.name, json.dumps(dict(b.input))[:300], len(out),
                         " (error)" if is_err else "")
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": is_err})
            messages.append({"role": "user", "content": results})
        else:
            log.warning("agent hit MAX_TOOL_ROUNDS for %r", question)

        if response is not None and response.stop_reason == "refusal":
            text = "I can't help with that one. I can answer questions about McMaster professors and courses."
        else:
            text = "\n".join(b.text for b in (response.content if response else []) if b.type == "text").strip()
        if not text:
            text = "Sorry, I couldn't work that out. Try rephrasing the question."
        return AgentResult(answer=text, professors=self.professors_in(text), tool_calls=calls, usage=usage,
                           seconds=round(time.time() - t0, 2))

    def professors_in(self, text: str, limit: int = 5) -> list[dict]:
        """Professor cards for the UI: professors named in the answer, in order of appearance."""
        low = text.lower()
        hits = []
        for _, r in self.profs.iterrows():
            i = low.find(r["name"].lower())
            if i >= 0:
                hits.append((i, r))
        out = []
        for _, r in sorted(hits, key=lambda x: x[0])[:limit]:
            out.append({"name": r["name"], "department": str(r.get("department") or ""),
                        "rmp_rating": None if pd.isna(r.get("rmp_avg_rating")) else float(r["rmp_avg_rating"]),
                        "rmp_num_ratings": None if pd.isna(r.get("rmp_num_ratings")) else int(r["rmp_num_ratings"])})
        return out
