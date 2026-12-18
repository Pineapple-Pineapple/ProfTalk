import asyncio
import datetime
import json
import logging
import pathlib
import re
import threading
import uuid
from typing import Literal

import anthropic
import pandas as pd
import yaml
from api import logic
from api.limits import DailyLimits, LimitReached, MonthlyBudget, cost, message
from api.nicknames import NICKNAME_GROUPS
from fastapi import APIRouter, HTTPException, Request, Response
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

router = APIRouter()
log = logging.getLogger("proftalk")

_settings = yaml.safe_load(pathlib.Path("settings.yaml").read_text()) or {}
ARTIFACTS_DIR = pathlib.Path(_settings["artifacts_dir"])
VECTOR_DB_DIR = pathlib.Path(_settings["vector_db_dir"])
INTENT_MODEL = _settings.get("intent_model", "claude-haiku-4-5-20251001")
SYNTHESIS_MODEL = _settings.get("synthesis_model", "claude-haiku-4-5-20251001")
RANKING_MIN_REVIEWS = int(_settings.get("ranking_min_reviews", 20))
MIN_DEPT_PROFS = int(_settings.get("min_dept_profs", 5))
MIN_LEVEL_REVIEWS = int(_settings.get("min_level_reviews", 5))
MIN_COURSE_REVIEWS = int(_settings.get("min_course_reviews", 5))
RECENCY_YEARS = int(_settings.get("recency_years", 5))
DEPT_PREFIX_THRESHOLD = float(_settings.get("dept_prefix_threshold", 0.75))
COURSE_RANK_MIN_RETAKE = int(_settings.get("course_rank_min_retake", 3))
COURSE_RANK_DIFFICULTY_W = float(_settings.get("course_rank_difficulty_w", 0.5))
COURSE_RANK_CLARITY_W = float(_settings.get("course_rank_clarity_w", 0.25))
COURSE_RANK_REGRET_W = float(_settings.get("course_rank_regret_w", 0.25))
RETRIEVAL_K = int(_settings.get("retrieval_k", 20))
RERANK_TOP_N = int(_settings.get("rerank_top_n", 5))
RANKING_TOP_N = int(_settings.get("ranking_top_n", 5))
RANKING_TEACHING_K = int(_settings.get("ranking_teaching_k", 2))
RANKING_COURSE_K = int(_settings.get("ranking_course_k", 4))
COURSE_QUERY_K = int(_settings.get("course_query_k", 3))
COURSE_CONTEXT_LIMIT = int(_settings.get("course_context_limit", 4))
MAX_EXPAND_CODES = int(_settings.get("max_expand_codes", 5))
LOOKUP_K = int(_settings.get("lookup_k", 4))
DISAMBIG_MAX_OPTIONS = int(_settings.get("disambig_max_options", 5))
INTENT_MAX_TOKENS = int(_settings.get("intent_max_tokens", 200))
SYNTHESIS_MAX_TOKENS = int(_settings.get("synthesis_max_tokens", 400))
SYNTHESIS_MAX_WORDS = int(_settings.get("synthesis_max_words", 180))
SEMANTIC_PROF_LIMIT = int(_settings.get("semantic_prof_limit", 3))
YEAR_COURSE_PROF_LIMIT = int(_settings.get("year_course_prof_limit", 5))
LOOKUP_PROF_LIMIT = int(_settings.get("lookup_prof_limit", 5))
SINGLE_PROF_LIMIT = int(_settings.get("single_prof_limit", 1))

_embeddings = HuggingFaceEmbeddings(
    model_name=_settings.get("embedding_model", "sentence-transformers/all-mpnet-base-v2"),
    encode_kwargs={"normalize_embeddings": True},
)
_db = Chroma(persist_directory=str(VECTOR_DB_DIR), embedding_function=_embeddings)
if _settings.get("retrieval_mode", "hybrid") == "hybrid":
    # Dense + BM25 keyword search fused with RRF; same similarity_search API (see bench/README.md).
    from api.hybrid import HybridStore
    _db = HybridStore(_db, fetch_k=int(_settings.get("retrieval_k", 30)))
_professors = pd.read_csv(ARTIFACTS_DIR / "professors.csv")
_excluded_prof_ids: set[str] = set(_settings.get("excluded_prof_ids") or [])
if _excluded_prof_ids:
    _professors = _professors[~_professors["prof_id"].isin(_excluded_prof_ids)]
    _chroma_col = _db._collection
    for _pid in _excluded_prof_ids:
        _existing = _chroma_col.get(where={"prof_id": {"$eq": _pid}}, include=[])
        if _existing["ids"]:
            _chroma_col.delete(ids=_existing["ids"])

def _merge_duplicate_profs(df):
    return logic.merge_duplicate_profs(df)

_professors = _merge_duplicate_profs(_professors)
_courses = pd.read_csv(ARTIFACTS_DIR / "courses.csv")
_course_codes: set[str] = set(_courses["course_code"].dropna())
_prof_by_full_name: dict[str, pd.Series] = {
    f"{r['first_name']} {r['last_name']}".lower(): r
    for _, r in _professors.iterrows()
}
_client = anthropic.Anthropic()
_reranker = CrossEncoder(_settings.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

# prof_id -> {course_level -> review_count}, e.g. {"abc": {1: 12, 2: 5}}
_reviews_df = pd.read_csv(ARTIFACTS_DIR / "reviews.csv")
_reviews_df["_level"] = _reviews_df["course_code"].str.extract(r'\s(\d)', expand=False).astype(float)
_reviews_df["_prefix"] = _reviews_df["course_code"].str.split().str[0]
_prof_level_map: dict[str, dict[int, int]] = {}
for _, _r in _reviews_df[_reviews_df["_level"].notna()].iterrows():
    _prof_level_map.setdefault(str(_r["prof_id"]), {})[int(_r["_level"])] = \
        _prof_level_map.get(str(_r["prof_id"]), {}).get(int(_r["_level"]), 0) + 1

# prof_ids with at least one review within RECENCY_YEARS for a currently-live course
_reviews_df["_date"] = pd.to_datetime(
    _reviews_df["date"].str.replace(" UTC", "", regex=False), errors="coerce", utc=True
)
_cutoff = pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=RECENCY_YEARS)
_recent_prof_ids: set[str] = set(
    _reviews_df[
        (_reviews_df["_date"] >= _cutoff) &
        (_reviews_df["course_code"].isin(_course_codes))
    ]["prof_id"].astype(str).unique()
)

# dept (lowercase) -> set of course code prefixes owned by that dept (>50% of reviews)
_dept_prefix_map: dict[str, set[str]] = logic.build_dept_prefix_map(
    _reviews_df, _professors, DEPT_PREFIX_THRESHOLD
)

# alias (lower-case) -> real course-code prefixes, e.g. "ibio" -> ["IBEHS", "IBH"]
_prefix_aliases: dict[str, list[str]] = {
    str(k).lower(): [str(p).upper() for p in (v or [])]
    for k, v in (_settings.get("course_prefix_aliases") or {}).items()
}

INTENT_SYSTEM = """\
Classify a question about McMaster professors. Reply with valid JSON only, no markdown.

Fields:
- kind: "semantic" | "ranking" | "lookup" | "disambig" | "comparison" | "stats" | "off_topic"
  - semantic: teaching style, personality, clarity, helpfulness, course quality/experience, attendance policy, OR any question that names a specific professor
  - ranking: ONLY for metric-based superlatives with no specific prof or course named — highest/lowest RMP rating, easiest/hardest marker, who to avoid across a department; ALSO which department/faculty has the best/worst professors (target="departments")
  - lookup: ONLY when asking WHO TEACHES a specific course code
  - disambig: professor referred to by last name only with no first name given
  - comparison: asking which of two or more named professors OR two course codes is better, worse, harder, or how they differ
  - stats: an aggregate number across a group — e.g. "average professor rating in computer science", "how many professors/courses are in X"
  - off_topic: completely unrelated to McMaster professors or courses (cooking, sports, other universities, etc.) — questions about McMaster course tools or systems (e.g. CalcCheck) are semantic, not off_topic
- target: "courses" | "professors" | "departments" — "courses" for hardest/easiest courses, "professors" for best/worst professor, "departments" for which department/faculty has the best/worst professors
- department: lowercase department name if clearly stated, else null
- prof_last_name: last name of a mentioned professor (only if it is clearly the last name), else null
- prof_first_name: first name if a professor is referred to by first name only OR as part of a full name, else null
- course_code: normalized course code if mentioned (e.g. "COMPSCI 2XC3"), else null
- semantic_query: rephrase for embedding search, expand abbreviations
- rank_by: "rating" | "difficulty" | "count" — use "difficulty" for easiest/hardest marker, "count" for most/fewest reviews, else "rating"
- rank_direction: "top" | "bottom" — "top" = best/highest/easiest/most, "bottom" = worst/lowest/hardest/fewest/avoid
- min_ratings: integer if the user requires a minimum number of RMP ratings (e.g. "more than 100 ratings", "at least 50 reviews"), else null
- min_rating: number 0-5 if the user requires a minimum overall rating (e.g. "rated above 4", "4+ stars"), else null
- course_level: 1|2|3|4 if a specific year (e.g. "first year", "second year") is mentioned, else null
- course_prefix: uppercase McMaster course code prefix when the department maps clearly to one (e.g. "SFWRENG" for software engineering, "COMPSCI" for computer science/CS, "MATH" for mathematics, "PHYSICS" for physics, "COMMERCE" for business/commerce), null if unclear. Set for both professor and course ranking queries.
- comparison_profs: when kind is "comparison", list of exactly the names as given (e.g. ["Kahl", "Emil"] or ["Scott", "Maccio"]), else null
- exclude_profs: list of professor names the user wants excluded (e.g. "a good CS prof who isn't Kahl" -> ["Kahl"], "besides Scott" -> ["Scott"]), else null
- stat: when kind is "stats", one of "avg_rating" | "count_profs" | "count_courses", else null

Rules:
- A professor referred to by first name only (e.g. "is Emil a bad prof?") → prof_first_name="Emil", prof_last_name=null
- A specific professor name → always kind="semantic"
- A specific course code with a quality/recommendation question → kind="semantic" with course_code set
- "who teaches X?" → kind="lookup"
- "who is the best/worst in [dept]?" with no course or prof → kind="ranking" ONLY if the question is purely about RMP score, not teaching qualities
- Questions about teaching qualities (clarity, helpfulness, approachability, who explains well, good for X year) → kind="semantic" even if phrased as "who is best at X"
- "easiest marker" → rank_by="difficulty", rank_direction="top"
- "hardest marker" or "who to avoid" → rank_by="difficulty"/"rating", rank_direction="bottom"
- "most reviews" / "most reviewed" → rank_by="count", rank_direction="top"
- "hardest/easiest courses/classes" → target="courses"; "worst/best professor/marker" → target="professors"
- "which department/faculty has the best/worst profs" → kind="ranking", target="departments"
- "average rating in [dept]", "how many profs/courses in [dept]" → kind="stats" with the matching stat
- "is COURSE_A harder than COURSE_B" → kind="comparison" (course codes go in comparison_profs)
- "a good prof who isn't X" / "besides X" / "other than X" → set exclude_profs=["X"]
Examples:
{"kind":"ranking","target":"courses","department":"computer science","prof_last_name":null,"prof_first_name":null,"course_code":null,"semantic_query":"hardest difficult computer science courses","rank_by":"difficulty","rank_direction":"bottom","course_level":null}
{"kind":"ranking","target":"professors","department":"computer science","prof_last_name":null,"prof_first_name":null,"course_code":null,"semantic_query":"worst lowest rated computer science professor","rank_by":"rating","rank_direction":"bottom","course_level":null}
{"kind":"semantic","department":"business","prof_last_name":null,"prof_first_name":null,"course_code":null,"semantic_query":"easiest first year business course low difficulty","rank_by":null,"rank_direction":null,"course_level":1}"""

ANSWER_SYSTEM = f"""\
You answer questions about McMaster University professors using student review data.
Be direct and specific. Name professors and course codes. Keep answers under {SYNTHESIS_MAX_WORDS} words.
Use professor names exactly as they appear in the context — do not alter, shorten, or modify them in any way.
When context includes course codes (e.g. COMMERCE 1BA3), you MUST name the specific course code — never say "his course" or "her class" without naming it.
The context begins with objective RMP numeric ratings — trust those numbers even when review text sounds positive or mixed.
Many RMP reviews are sarcastic; reconcile them with the actual score.
Reviews include the month and year they were written in brackets — factor in recency when relevant.
If the context marks a course "[RETIRED COURSE — no longer offered at McMaster]", state that the course is no longer offered.
Do not say "based on the data" or "according to reviews" — just answer."""


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    source: Literal["app", "site"] = "app"  # "site": the ask box on samueld.ca


_limits = DailyLimits(
    good=int(_settings.get("daily_good", 5)),
    per_day=int(_settings.get("daily_total", 10)),
    site_per_day=int(_settings.get("daily_site", 1)),
    address_good=int(_settings.get("daily_address_good", 30)),
    address_per_day=int(_settings.get("daily_address_total", 100)),
)
_budget = MonthlyBudget(
    _settings.get("budget_file", "data/spend.json"),
    good_until=float(_settings.get("monthly_budget_good", 8)),
    stop_at=float(_settings.get("monthly_budget", 10)),
)
AGENT_MODEL = _settings.get("agent_model", "claude-opus-5-5")
AGENT_MODEL_CHEAP = _settings.get("agent_model_cheap", "claude-haiku-5-5")
CLASSIC_COST = 0.01  # generous flat charge for the classic pipeline, which doesn't report its usage
VISITOR_COOKIE = "proftalk_visitor"


QUERY_MODE = _settings.get("query_mode", "classic")  # "agent": tool-use agent (api/agent.py), else classic
_agents: dict = {}
_agents_lock = threading.Lock()


def _agent(model: str = AGENT_MODEL):
    """Built on first use: SQL tables over the same data the classic pipeline loaded, shared by every model."""
    with _agents_lock:
        if model not in _agents:
            from api.agent import Agent, build_database
            con = next(iter(_agents.values())).con if _agents else build_database(
                _professors, pd.read_csv(ARTIFACTS_DIR / "professors.csv"), _reviews_df, _courses, RECENCY_YEARS)
            _agents[model] = Agent(
                con=con, store=_db, rerank=_rerank, professors=_professors, client=_client,
                resolve_name=lambda first, last: logic.resolve_named_prof(
                    first, last, _professors, NICKNAME_GROUPS, DISAMBIG_MAX_OPTIONS),
                model=model, effort=_settings.get("agent_effort", "medium"),
                min_reviews=RANKING_MIN_REVIEWS, recency_years=RECENCY_YEARS, max_words=SYNTHESIS_MAX_WORDS,
            )
        return _agents[model]


def _visitor(request: Request, response: Response) -> str:
    """The browser's random ID, setting one on its first question."""
    try:
        return str(uuid.UUID(request.cookies.get(VISITOR_COOKIE, "")))
    except ValueError:
        visitor = str(uuid.uuid4())
        response.set_cookie(VISITOR_COOKIE, visitor, max_age=60 * 60 * 24 * 365, httponly=True,
                            secure=request.headers.get("x-forwarded-proto") == "https", samesite="lax")
        return visitor


def _address(request: Request) -> str:
    """Caddy is the only way in and replaces X-Forwarded-For, so its last entry is the real client."""
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return forwarded or (request.client.host if request.client else "")


# A plain function, so FastAPI runs it in a worker thread: an answer takes about 10 s of blocking work, which
# would otherwise freeze the page and every other question until it finished.
@router.post("/query")
def ask(req: QueryRequest, request: Request, response: Response):
    visitor = _visitor(request, response)
    try:
        spent = _budget.spent()
        if spent >= _budget.stop_at:
            raise LimitReached("budget")
        ticket = _limits.take(visitor, _address(request), req.source, good_available=spent < _budget.good_until)
    except LimitReached as e:
        log.info("limit reached: %s", e.scope)
        raise HTTPException(429, {"scope": e.scope, "message": message(e)}) from None
    try:
        answer = asyncio.run(query(req, AGENT_MODEL if ticket.good else AGENT_MODEL_CHEAP))
    except Exception:
        ticket.give_back()
        raise
    return {**answer, "questions_left": ticket.left}


async def query(req: QueryRequest, model: str = AGENT_MODEL):
    log.info("query: %s", req.query)
    if QUERY_MODE == "agent":
        try:
            r = _agent(model).answer(req.query)
            log.info("agent: %s, %d tool calls, %.1fs, usage %s", model, len(r.tool_calls), r.seconds, r.usage)
            _budget.spend(cost(model, r.usage))
            return {"kind": "agent", "answer": r.answer, "professors": r.professors}
        except Exception:
            log.exception("agent failed; falling back to the classic pipeline")
    _budget.spend(CLASSIC_COST)
    intent = _extract_intent(req.query)
    kind = intent.get("kind") or "semantic"
    log.info("intent: kind=%s target=%s dept=%s prefix=%s prof=%s course=%s level=%s rank=%s/%s",
             kind,
             intent.get("target"),
             intent.get("department"),
             intent.get("course_prefix"),
             f"{intent.get('prof_first_name')} {intent.get('prof_last_name')}".strip(),
             intent.get("course_code"),
             intent.get("course_level"),
             intent.get("rank_by"),
             intent.get("rank_direction"))

    # A bare/explicit code the user typed beats the model's guess (handles "1za3", "2lc3").
    # A real course code also means the question is on-topic, even if the model said otherwise.
    raw_code = _raw_course_code(req.query)
    if raw_code:
        intent["course_code"] = raw_code
        if kind == "off_topic":
            kind = intent["kind"] = "semantic"

    # Course-vs-course comparison is detected from the text: the model labels it
    # inconsistently (sometimes "comparison", sometimes "semantic"), so two real course
    # codes plus comparison phrasing routes here regardless of kind.
    cmp_codes = logic.raw_course_codes(req.query, _course_codes)
    if len(cmp_codes) >= 2 and (kind == "comparison" or re.search(
            r"\b(harder|easier|tougher|better|worse|vs|versus|compare|than)\b", req.query, re.I)):
        return _handle_course_comparison(req.query, cmp_codes)

    if kind == "off_topic":
        return {"kind": "off_topic", "answer": "I can only answer questions about McMaster University professors and courses.", "professors": []}

    # Professors the user asked to exclude ("a good prof who isn't Kahl").
    excluded = _excluded_names(intent)

    if kind == "comparison":
        return _handle_comparison(req.query, intent)

    if kind == "stats":
        return _handle_stats(req.query, intent)

    if kind == "ranking" and not intent.get("course_code"):
        if intent.get("target") == "departments":
            return _handle_dept_ranking(req.query, intent)
        if intent.get("target") == "courses":
            return _handle_course_ranking(req.query, intent)
        return _handle_ranking(req.query, intent, exclude=excluded)

    if kind == "lookup" and intent.get("course_code"):
        return _handle_lookup(req.query, intent["course_code"])

    # Full-name match: catches post-disambig queries like "Tell me about Lydia Chen in ..."
    query_lower = req.query.lower()
    full_name_matches = [row for name, row in _prof_by_full_name.items() if name in query_lower]
    if len(full_name_matches) == 1:
        r = full_name_matches[0]
        if f"{r['first_name']} {r['last_name']}" not in excluded:
            return _handle_single_prof(req.query, intent, r)

    # Resolve a named professor, tolerating swapped first/last slots, nicknames
    # (Vince->Vincent) and misspelled surnames (maclean->McLean). When resolution
    # relied on a guess, `note` carries the canonical name so the answer can clarify it.
    # A professor named only to be excluded must not become the subject of the answer.
    resolved = logic.resolve_named_prof(
        intent.get("prof_first_name"), intent.get("prof_last_name"),
        _professors, NICKNAME_GROUPS, DISAMBIG_MAX_OPTIONS,
    )
    if resolved["kind"] == "single":
        r = resolved["row"]
        if f"{r['first_name']} {r['last_name']}" not in excluded:
            return _handle_single_prof(req.query, intent, r, note=resolved.get("note"))
    elif resolved["kind"] == "disambig":
        return resolved["response"]

    return _handle_semantic(req.query, intent, exclude=excluded)


def _rerank(query: str, docs: list, top_n: int) -> list:
    if len(docs) <= top_n:
        return docs
    pairs = [(query, doc.page_content) for doc in docs]
    scores = _reranker.predict(pairs)
    return [doc for _, doc in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)[:top_n]]


def _first_text(msg) -> str:
    """First text block's text, skipping any leading thinking blocks (present when
    the model runs with thinking enabled, e.g. Sonnet)."""
    for block in msg.content:
        if getattr(block, "type", None) == "text":
            return block.text
    return ""


def _no_thinking(model: str) -> dict:
    """Haiku 5.x thinks by default, which can use up the small max_tokens of the intent and
    synthesis calls before any text is written; those calls don't need it."""
    return {"thinking": {"type": "disabled"}} if model.startswith("claude-haiku-5") else {}


def _extract_intent(query: str) -> dict:
    msg = _client.messages.create(
        model=INTENT_MODEL,
        max_tokens=INTENT_MAX_TOKENS,
        **_no_thinking(INTENT_MODEL),
        system=INTENT_SYSTEM,
        messages=[{"role": "user", "content": query}],
    )
    text = _first_text(msg).strip()
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        text = m.group(0)
    try:
        return json.loads(text)
    except Exception:
        return {"kind": "semantic", "semantic_query": query}


def _expand_partial_code(code):
    return logic.expand_partial_code(code, _course_codes)


def _raw_course_code(query):
    return logic.raw_course_code(query, _course_codes)


def _handle_semantic(query: str, intent: dict, exclude: set = None) -> dict:
    exclude = exclude or set()
    search_q = intent.get("semantic_query") or query
    dept = (intent.get("department") or "").strip().lower()
    course_code = (intent.get("course_code") or "").strip()
    course_level = intent.get("course_level")

    if course_code:
        return _handle_course_query(query, search_q, course_code)

    if course_level and not course_code:
        return _handle_year_course_query(query, search_q, dept, int(course_level),
                                         rank_by=intent.get("rank_by"),
                                         rank_direction=intent.get("rank_direction"))

    # Keep an excluded professor's name out of the search text so it doesn't dominate
    # retrieval ("a good CS prof who isn't Kahl" must not pull Kahl's reviews).
    for nm in exclude:
        for tok in nm.split():
            search_q = re.sub(rf"\b{re.escape(tok)}\b", " ", search_q, flags=re.I)

    docs = []
    if dept:
        # The model's department string may not exactly match the stored value
        # (e.g. "math" vs "mathematics"); if the filter finds nothing, drop it
        # rather than failing — the semantic query still ranks the right dept highly.
        try:
            docs = _db.similarity_search(
                search_q, k=RETRIEVAL_K,
                filter={"$and": [{"aspect": {"$eq": "teaching"}}, {"department": {"$eq": dept}}]},
            )
        except Exception:
            docs = []
    if not docs:
        docs = _db.similarity_search(search_q, k=RETRIEVAL_K, filter={"aspect": "teaching"})

    if exclude:
        docs = [d for d in docs if d.metadata.get("name") not in exclude]

    if not docs:
        return {"kind": "error", "answer": "No results found for that question."}

    docs = _rerank(query, docs, RERANK_TOP_N)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    answer = _synthesize(query, context, docs)
    return {"kind": "semantic", "answer": answer, "professors": _unique_profs(docs, limit=SEMANTIC_PROF_LIMIT)}


def _handle_course_query(query: str, search_q: str, course_code: str) -> dict:
    target_codes = _expand_partial_code(course_code)

    if not target_codes:
        return {"kind": "semantic", "answer": f"No review data found for {course_code}.", "professors": []}

    docs: list = []
    for code in target_codes[:MAX_EXPAND_CODES]:
        for aspect in ("course_info", "course"):
            docs.extend(_db.similarity_search(
                search_q, k=COURSE_QUERY_K,
                filter={"$and": [{"aspect": {"$eq": aspect}}, {"course_code": {"$eq": code}}]},
            ))

    if not docs:
        return {"kind": "semantic", "answer": f"No review data found for {course_code}.", "professors": []}

    context = "\n\n---\n\n".join(d.page_content for d in docs[:COURSE_CONTEXT_LIMIT])
    # When the user asks about grades, prepend a computed grade distribution so the
    # answer is grounded in real numbers rather than a few anecdotes.
    hint = None
    if re.search(r"\b(grade|grades|gpa|mark|marks)\b", query, re.I):
        dist = _grade_distribution(target_codes[:MAX_EXPAND_CODES])
        if dist:
            context = dist + "\n\n---\n\n" + context
            hint = "Summarize the reported grade distribution given at the top of the context."
    answer = _synthesize(query, context, docs, hint=hint)
    return {"kind": "semantic", "answer": answer, "professors": _unique_profs(docs, limit=3)}


def _prof_difficulty(name: str) -> float:
    parts = name.split(" ", 1)
    if len(parts) < 2:
        return 5.0
    row = _professors[(_professors["first_name"] == parts[0]) & (_professors["last_name"] == parts[1])]
    return float(row.iloc[0]["rmp_avg_difficulty"]) if not row.empty else 5.0


def _handle_year_course_query(query: str, search_q: str, dept: str, level: int,
                               rank_by: str = None, rank_direction: str = None) -> dict:
    where: dict = {"aspect": {"$eq": "course"}}
    if dept:
        where = {"$and": [{"aspect": {"$eq": "course"}}, {"department": {"$eq": dept}}]}
    try:
        docs = _db.similarity_search(search_q, k=RETRIEVAL_K, filter=where)
    except Exception:
        docs = _db.similarity_search(search_q, k=RETRIEVAL_K, filter={"aspect": {"$eq": "course"}})
    docs = [d for d in docs if d.metadata.get("course_code", "").split()[-1][:1] == str(level)]
    if not docs:
        return {"kind": "semantic", "answer": f"No review data found for year {level} courses in {dept or 'that department'}.", "professors": []}

    if rank_by == "difficulty":
        descending = rank_direction == "bottom"
        seen_profs: dict[str, float] = {}
        for d in docs:
            name = d.metadata.get("name", "")
            if name and name not in seen_profs:
                seen_profs[name] = _prof_difficulty(name)
        ranked_profs = set(
            sorted(seen_profs, key=lambda n: seen_profs[n], reverse=descending)[:RANKING_TOP_N]
        )
        docs = [d for d in docs if d.metadata.get("name") in ranked_profs]

    docs = _rerank(query, docs, RERANK_TOP_N)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    answer = _synthesize(query, context, docs)
    return {"kind": "semantic", "answer": answer, "professors": _unique_profs(docs, limit=YEAR_COURSE_PROF_LIMIT)}


def _handle_lookup(query: str, course_code: str) -> dict:
    target_codes = _expand_partial_code(course_code)

    if not target_codes:
        return {"kind": "lookup", "answer": f"No professors found for {course_code} in the database.", "professors": []}

    docs: list = []
    for code in target_codes[:MAX_EXPAND_CODES]:
        docs.extend(_db.similarity_search(
            query, k=LOOKUP_K,
            filter={"$and": [{"aspect": {"$eq": "course"}}, {"course_code": {"$eq": code}}]},
        ))

    if not docs:
        return {"kind": "lookup", "answer": f"No professors found for {course_code} in the database.", "professors": []}

    context = "\n\n---\n\n".join(d.page_content for d in docs[:LOOKUP_K])
    answer = _synthesize(query, context, docs)
    return {"kind": "lookup", "answer": answer, "professors": _unique_profs(docs, limit=LOOKUP_PROF_LIMIT)}



def _handle_single_prof(query: str, intent: dict, prof_row: pd.Series, note: str = None) -> dict:
    prof_name = f"{prof_row['first_name']} {prof_row['last_name']}"
    all_docs = _db.similarity_search(
        query, k=20,
        filter={"name": {"$eq": prof_name}},
    )
    if not all_docs:
        return {"kind": "semantic", "answer": f"No review data found for {prof_name}.", "professors": []}

    course_docs = sorted(
        [d for d in all_docs if d.metadata.get("aspect") == "course"],
        key=lambda d: d.metadata.get("num_ratings", 0),
        reverse=True,
    )[:RERANK_TOP_N]
    other_docs = _rerank(query, [d for d in all_docs if d.metadata.get("aspect") != "course"], RERANK_TOP_N)

    docs = other_docs + course_docs
    # When the name was resolved via a nickname or spelling correction, make the answer
    # transparent that it's interpreting the name rather than silently assuming.
    hint = None
    if note:
        hint = (f"The user named the professor imprecisely (a nickname or misspelling); "
                f"you are describing {note}. Open by briefly confirming you mean {note}.")
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    answer = _synthesize(query, context, docs, hint=hint)
    return {"kind": "semantic", "answer": answer, "professors": _unique_profs(docs, limit=SINGLE_PROF_LIMIT)}


def _handle_course_ranking(query: str, intent: dict) -> dict:
    dept = (intent.get("department") or "").strip().lower()
    rank_direction = intent.get("rank_direction") or "bottom"
    course_level = intent.get("course_level")
    course_prefix = (intent.get("course_prefix") or "").strip().upper()
    prefixes = logic.alias_prefixes(course_prefix, dept, query, _prefix_aliases)
    using_prefix = bool(prefixes)

    if prefixes:
        # Filter by course prefix directly — professor department is irrelevant.
        # This includes cross-dept professors (e.g. a SE prof teaching a COMPSCI course).
        merged = _reviews_df.copy()
    else:
        prof_df = _professors.copy()
        if dept:
            prof_df = prof_df[prof_df["department"].str.lower().str.contains(dept, na=False)]
        merged = _reviews_df.merge(prof_df[["prof_id"]], on="prof_id", how="inner")

    merged = merged[merged["_date"] >= _cutoff]
    if course_level:
        merged = merged[merged["_level"] == float(course_level)]

    course_stats = (
        merged.groupby("course_code")
        .agg(
            num_reviews=("review_id", "count"),
            avg_difficulty=("difficulty_rating", "mean"),
            avg_clarity=("clarity_rating", "mean"),
            pct_no_retake=("would_take_again", lambda s: logic.regret(s, COURSE_RANK_MIN_RETAKE)),
        )
        .reset_index()
    )
    course_stats = course_stats[course_stats["num_reviews"] >= MIN_COURSE_REVIEWS]
    course_stats = course_stats[course_stats["avg_difficulty"].notna()]
    course_stats = course_stats[course_stats["course_code"].isin(_course_codes)]

    if prefixes:
        course_stats = course_stats[
            course_stats["course_code"].str.split().str[0].isin(prefixes)
        ]
    elif dept:
        allowed_prefixes: set[str] = set()
        for map_dept, prefixes in _dept_prefix_map.items():
            if dept in map_dept:
                allowed_prefixes.update(prefixes)
        if allowed_prefixes:
            course_stats = course_stats[
                course_stats["course_code"].str.split().str[0].isin(allowed_prefixes)
            ]

    if course_stats.empty:
        scope = f" in {course_prefix or dept}" if (course_prefix or dept) else ""
        return {"kind": "semantic", "answer": f"No course data found{scope}.", "professors": []}

    # Normalise each dimension 0-1 across the candidate set, then combine
    course_stats["score"] = logic.course_score(
        course_stats, COURSE_RANK_DIFFICULTY_W, COURSE_RANK_CLARITY_W, COURSE_RANK_REGRET_W
    )

    descending = rank_direction == "bottom"
    ranked_codes = (
        course_stats.sort_values("score", ascending=not descending)
        .head(RANKING_TOP_N)["course_code"]
        .tolist()
    )

    context_docs: list = []
    for code in ranked_codes:
        context_docs.extend(_db.similarity_search(
            query, k=1,
            filter={"$and": [{"aspect": {"$eq": "course_info"}}, {"course_code": {"$eq": code}}]},
        ))
        context_docs.extend(_db.similarity_search(
            query, k=COURSE_QUERY_K,
            filter={"$and": [{"aspect": {"$eq": "course"}}, {"course_code": {"$eq": code}}]},
        ))

    if not context_docs:
        return {"kind": "semantic", "answer": "No course data found.", "professors": []}

    label = "hardest" if descending else "easiest"
    hint = (
        f"Lead with the course code and title. Explain why each course is {label} based on the reviews. "
        "Mention which professor(s) teach it as supporting context, not the focus."
    )
    context = "\n\n---\n\n".join(d.page_content for d in context_docs)
    answer = _synthesize(query, context, context_docs, hint=hint)
    # When using a direct course prefix, professors span multiple RMP departments — don't filter sidebar by dept
    sidebar_dept = None if using_prefix else (dept or None)
    return {"kind": "ranking", "answer": answer, "professors": _unique_profs(context_docs, limit=YEAR_COURSE_PROF_LIMIT, dept=sidebar_dept)}


def _resolve_prof_name(name, course_code=None):
    return logic.resolve_prof_name(
        name, _professors, _prof_by_full_name, _reviews_df,
        DISAMBIG_MAX_OPTIONS, course_code=course_code,
    )


def _handle_comparison(query: str, intent: dict) -> dict:
    names = intent.get("comparison_profs") or []
    if len(names) < 2:
        return {"kind": "semantic", "answer": "I couldn't identify two professors to compare.", "professors": []}

    raw_code = (intent.get("course_code") or "").strip()
    if raw_code:
        expanded = _expand_partial_code(raw_code)
        course_code = expanded[0] if expanded else raw_code
    else:
        course_code = None

    resolved = []
    for name in names[:2]:
        result = _resolve_prof_name(name, course_code=course_code)
        if isinstance(result, dict):
            return result
        resolved.append(result)

    docs = []
    for prof_row in resolved:
        prof_name = f"{prof_row['first_name']} {prof_row['last_name']}"
        for aspect in ("teaching", "grading"):
            docs.extend(_db.similarity_search(
                query, k=2,
                filter={"$and": [{"name": {"$eq": prof_name}}, {"aspect": {"$eq": aspect}}]},
            ))
        docs.extend(_db.similarity_search(
            query, k=3,
            filter={"$and": [{"name": {"$eq": prof_name}}, {"aspect": {"$eq": "course"}}]},
        ))

    if not docs:
        return {"kind": "semantic", "answer": "No review data found for these professors.", "professors": []}

    name_a = f"{resolved[0]['first_name']} {resolved[0]['last_name']}"
    name_b = f"{resolved[1]['first_name']} {resolved[1]['last_name']}"

    # Determine which professors actually teach the mentioned course so the LLM
    # doesn't recommend someone for a course they don't teach.
    course_note = ""
    if course_code:
        taught_pids = set(
            _reviews_df[_reviews_df["course_code"] == course_code]["prof_id"].astype(str)
        )
        doesnt_teach = [
            f"{r['first_name']} {r['last_name']}"
            for r in resolved
            if str(r["prof_id"]) not in taught_pids
        ]
        if doesnt_teach:
            course_note = (
                f" IMPORTANT: {' and '.join(doesnt_teach)} does NOT have student reviews for "
                f"{course_code} and likely does not teach it. Do not recommend them for {course_code} "
                f"specifically — instead note which courses they do teach that cover similar material."
            )

    hint = (
        f"Compare {name_a} and {name_b} directly. Cover: teaching clarity, grading/difficulty, "
        f"student satisfaction, and what type of student each suits. Give a clear recommendation."
        + course_note
    )
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    answer = _synthesize(query, context, docs, hint=hint)
    profs = [
        {
            "name": name_a,
            "department": str(resolved[0].get("department") or ""),
            "rmp_rating": round(float(resolved[0]["rmp_avg_rating"]), 1),
            "rmp_num_ratings": int(resolved[0]["rmp_num_ratings"]),
        },
        {
            "name": name_b,
            "department": str(resolved[1].get("department") or ""),
            "rmp_rating": round(float(resolved[1]["rmp_avg_rating"]), 1),
            "rmp_num_ratings": int(resolved[1]["rmp_num_ratings"]),
        },
    ]
    return {"kind": "comparison", "answer": answer, "professors": profs}


def _handle_ranking(query: str, intent: dict, exclude: set = None) -> dict:
    exclude = exclude or set()
    dept = (intent.get("department") or "").strip().lower()
    rank_by = intent.get("rank_by") or "rating"
    rank_direction = intent.get("rank_direction") or "top"
    ascending = rank_direction == "bottom"
    course_level = intent.get("course_level")

    course_prefix = (intent.get("course_prefix") or "").strip().upper()
    prefixes = logic.alias_prefixes(course_prefix, dept, query, _prefix_aliases)

    df = _professors.copy()
    if prefixes:
        # Use course activity to define membership (which prefixes a prof teaches),
        # not the RMP department label. Aliases (e.g. ibio -> IBEHS/IBH) expand here.
        prefix_prof_ids = set(
            _reviews_df[
                (_reviews_df["_date"] >= _cutoff) &
                (_reviews_df["course_code"].str.split().str[0].isin(prefixes)) &
                (_reviews_df["course_code"].isin(_course_codes))
            ]["prof_id"].astype(str).unique()
        )
        df = df[df["prof_id"].astype(str).isin(prefix_prof_ids)]
    else:
        df = df[df["prof_id"].astype(str).isin(_recent_prof_ids)]
        if dept:
            df = df[df["department"].str.lower().str.contains(dept, na=False)]

    if course_level:
        level = int(course_level)
        df = df[df["prof_id"].apply(
            lambda pid: _prof_level_map.get(str(pid), {}).get(level, 0) >= MIN_LEVEL_REVIEWS
        )]
    else:
        if rank_by != "count":
            df = df[df["rmp_num_ratings"] >= RANKING_MIN_REVIEWS]

    if exclude:
        df = df[~(df["first_name"] + " " + df["last_name"]).isin(exclude)]

    # user-specified thresholds, e.g. "more than 100 ratings", "rated above 4"
    min_ratings = intent.get("min_ratings")
    min_rating = intent.get("min_rating")
    if min_ratings:
        try:
            df = df[df["rmp_num_ratings"] >= int(float(min_ratings))]
        except (TypeError, ValueError):
            pass
    if min_rating:
        try:
            df = df[df["rmp_avg_rating"] >= float(min_rating)]
        except (TypeError, ValueError):
            pass

    if df.empty:
        where = dept or (course_prefix.lower() if course_prefix else "")
        suffix = f" for '{where}'" if where else ""
        return {
            "kind": "ranking",
            "answer": f"I couldn't find ranking data{suffix}. Try naming a department such as "
                      "computer science, math, or engineering.",
            "professors": [],
        }

    scope = f" in {dept}" if dept else ""
    level_scope = f" (year {course_level})" if course_level else ""

    if rank_by == "difficulty":
        diff_ascending = rank_direction != "bottom"
        df = df.sort_values("rmp_avg_difficulty", ascending=diff_ascending).head(RANKING_TOP_N)
        label = "Easiest" if diff_ascending else "Hardest"
        header = f"{label} markers{scope}{level_scope}:"
    elif rank_by == "count":
        df = df.sort_values("rmp_num_ratings", ascending=ascending).head(RANKING_TOP_N)
        label = "Most" if not ascending else "Fewest"
        header = f"{label} reviewed professors{scope}{level_scope}:"
    else:
        df = df.sort_values("rmp_avg_rating", ascending=ascending).head(RANKING_TOP_N)
        header = f"{'Lowest' if ascending else 'Top'}-rated professors{scope}{level_scope}:"

    profs = [
        {
            "name": f"{r['first_name']} {r['last_name']}",
            "department": r.get("department") or "",
            "rmp_rating": round(float(r["rmp_avg_rating"]), 1),
            "rmp_num_ratings": int(r["rmp_num_ratings"]),
        }
        for _, r in df.iterrows()
    ]

    docs = []
    for _, prof_row in df.iterrows():
        prof_name = f"{prof_row['first_name']} {prof_row['last_name']}"
        d = _db.similarity_search(
            query, k=RANKING_TEACHING_K,
            filter={"$and": [{"name": {"$eq": prof_name}}, {"aspect": {"$eq": "teaching"}}]},
        )
        docs.extend(d)
        if course_level:
            level_str = str(int(course_level))
            course_d = _db.similarity_search(
                query, k=RANKING_COURSE_K,
                filter={"$and": [{"name": {"$eq": prof_name}}, {"aspect": {"$eq": "course"}}]},
            )
            docs.extend(
                cd for cd in course_d
                if cd.metadata.get("course_code", "").split()[-1][:1] == level_str
                and cd.metadata.get("course_code") in _course_codes
            )

    if docs:
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        answer = _synthesize(query, context, docs)
        if course_level:
            for d in docs:
                if d.metadata.get("aspect") == "course":
                    name = d.metadata.get("name", "")
                    code = d.metadata.get("course_code", "")
                    if name and code and name in answer and code not in answer:
                        answer = answer.replace(name, f"{name} ({code})", 1)
    else:
        answer = header

    return {"kind": "ranking", "answer": answer, "professors": profs}


def _disambig_response(last_name, matches):
    return logic.disambig_response(last_name, matches, DISAMBIG_MAX_OPTIONS)


def _rating_header(docs) -> str:
    seen: set[str] = set()
    lines = []
    for doc in docs:
        name = doc.metadata.get("name")
        if not name or name in seen:
            continue
        seen.add(name)
        parts = name.split(" ", 1)
        if len(parts) < 2:
            continue
        row = _professors[(_professors["first_name"] == parts[0]) & (_professors["last_name"] == parts[1])]
        if row.empty:
            continue
        r = row.iloc[0]
        rating = r.get("rmp_avg_rating")
        num = r.get("rmp_num_ratings")
        diff = r.get("rmp_avg_difficulty")
        again = r.get("rmp_pct_would_take_again")
        if pd.isna(rating):
            continue
        again_str = f", {int(again)}% would take again" if pd.notna(again) and again >= 0 else ""
        lines.append(f"{name}: {float(rating):.1f}/5.0 overall ({int(num)} ratings), difficulty {float(diff):.1f}/5.0{again_str}")
    return "Objective RMP ratings:\n" + "\n".join(lines) if lines else ""


def _synthesize(query: str, context: str, docs=None, hint: str = None) -> str:
    if docs:
        header = _rating_header(docs)
        if header:
            context = header + "\n\n---\n\n" + context
    today = datetime.date.today().strftime("%B %Y")
    system = f"Today is {today}.\n\n{ANSWER_SYSTEM}"
    if hint:
        system += f"\n\n{hint}"
    msg = _client.messages.create(
        model=SYNTHESIS_MODEL,
        max_tokens=SYNTHESIS_MAX_TOKENS,
        **_no_thinking(SYNTHESIS_MODEL),
        system=system,
        messages=[{"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"}],
    )
    return _first_text(msg)


def _unique_profs(docs, limit: int, dept: str = None) -> list[dict]:
    seen: set[str] = set()
    result = []
    for doc in docs:
        name = doc.metadata.get("name")
        if not name or name in seen:
            continue
        doc_dept = (doc.metadata.get("department") or "").lower()
        if dept and dept not in doc_dept:
            continue
        seen.add(name)
        result.append({
            "name": name,
            "department": doc.metadata.get("department") or "",
            "rmp_rating": doc.metadata.get("rmp_rating"),
            "rmp_num_ratings": doc.metadata.get("rmp_num_ratings"),
        })
        if len(result) >= limit:
            break
    return result


def _excluded_names(intent: dict) -> set:
    """Canonical full names the user asked to exclude (e.g. "Kahl" -> {"Wolfram Kahl"})."""
    names: set = set()
    for raw in (intent.get("exclude_profs") or []):
        parts = str(raw).split()
        if not parts:
            continue
        first, last = (parts[0], parts[-1]) if len(parts) >= 2 else (None, parts[0])
        res = logic.resolve_named_prof(first, last, _professors, NICKNAME_GROUPS, DISAMBIG_MAX_OPTIONS)
        if res["kind"] == "single":
            r = res["row"]
            names.add(f"{r['first_name']} {r['last_name']}")
        elif res["kind"] == "disambig":
            for opt in res["response"].get("disambig_options", []):
                names.add(opt["name"])
    return names


def _grade_distribution(codes: list) -> str:
    """One-line reported-grade distribution for the given course codes, or '' if none."""
    sub = _reviews_df[_reviews_df["course_code"].isin(codes)]
    grades = sub["grade"].dropna().astype(str).str.strip()
    grades = grades[~grades.str.lower().isin({"", "rather not say", "not sure", "not sure yet",
                                              "n/a", "na", "none", "audit/no grade"})]
    if grades.empty:
        return ""
    counts = grades.value_counts()
    total = int(counts.sum())
    parts = [f"{g}: {int(n)} ({100 * int(n) / total:.0f}%)" for g, n in counts.head(8).items()]
    return f"Reported grades for {'/'.join(codes)} ({total} reviews stating a grade): " + ", ".join(parts)


def _handle_dept_ranking(query: str, intent: dict) -> dict:
    ascending = (intent.get("rank_direction") or "top") == "bottom"
    df = _professors[_professors["rmp_num_ratings"] >= RANKING_MIN_REVIEWS]
    grp = (
        df.groupby("department")
        .agg(avg_rating=("rmp_avg_rating", "mean"), n_profs=("prof_id", "count"))
        .reset_index()
    )
    grp = grp[grp["n_profs"] >= MIN_DEPT_PROFS]
    if grp.empty:
        return {"kind": "ranking", "answer": "Not enough rated professors to rank departments.", "professors": []}
    grp = grp.sort_values("avg_rating", ascending=ascending).head(RANKING_TOP_N)
    lines = [
        f"{r['department']}: average rating {r['avg_rating']:.2f}/5.0 across {int(r['n_profs'])} well-rated professors"
        for _, r in grp.iterrows()
    ]
    label = "Lowest" if ascending else "Highest"
    context = (f"{label}-rated departments by mean professor rating "
               f"(professors with >= {RANKING_MIN_REVIEWS} ratings):\n" + "\n".join(lines))
    hint = ("Answer which department has the best (or worst) professors using these aggregate "
            "means. Lead with the top department and its average; mention a couple of runners-up.")
    answer = _synthesize(query, context, docs=None, hint=hint)
    return {"kind": "ranking", "answer": answer, "professors": []}


def _handle_course_comparison(query: str, codes: list) -> dict:
    codes = codes[:2]
    rows = []
    for code in codes:
        sub = _reviews_df[(_reviews_df["course_code"] == code) & (_reviews_df["_date"] >= _cutoff)]
        if sub.empty:
            sub = _reviews_df[_reviews_df["course_code"] == code]
        crow = _courses[_courses["course_code"] == code]
        title = str(crow.iloc[0].get("title") or "") if not crow.empty else ""
        rows.append((code, title, sub["difficulty_rating"].mean(), sub["clarity_rating"].mean(), len(sub)))
    stat_lines = [
        f"{code} ({title}): difficulty {d:.1f}/5.0, clarity {c:.1f}/5.0, {n} reviews"
        for code, title, d, c, n in rows
    ]
    context_docs = []
    for code in codes:
        for aspect in ("course_info", "course"):
            context_docs.extend(_db.similarity_search(
                query, k=2,
                filter={"$and": [{"aspect": {"$eq": aspect}}, {"course_code": {"$eq": code}}]},
            ))
    context = "Course comparison (averages across recent reviews):\n" + "\n".join(stat_lines)
    if context_docs:
        context += "\n\n---\n\n" + "\n\n---\n\n".join(d.page_content for d in context_docs)
    hint = (f"Compare {codes[0]} and {codes[1]} directly on difficulty and student experience. "
            "Use the numeric averages to say which is harder, and explain why from the reviews.")
    answer = _synthesize(query, context, context_docs, hint=hint)
    return {"kind": "comparison", "answer": answer, "professors": _unique_profs(context_docs, limit=4)}


def _handle_stats(query: str, intent: dict) -> dict:
    stat = intent.get("stat") or "avg_rating"
    dept = (intent.get("department") or "").strip().lower()
    course_prefix = (intent.get("course_prefix") or "").strip().upper()
    prefixes = logic.alias_prefixes(course_prefix, dept, query, _prefix_aliases)

    df = _professors
    scope = "McMaster"
    if prefixes:
        pids = set(_reviews_df[_reviews_df["course_code"].str.split().str[0].isin(prefixes)]["prof_id"].astype(str))
        df = df[df["prof_id"].astype(str).isin(pids)]
        scope = "/".join(sorted(prefixes))
    elif dept:
        df = df[df["department"].str.lower().str.contains(dept, na=False)]
        scope = dept

    if stat == "count_courses":
        merged = _reviews_df.merge(df[["prof_id"]], on="prof_id", how="inner")
        codes = merged["course_code"].dropna()
        codes = codes[codes.isin(_course_codes)]
        if prefixes:
            codes = codes[codes.str.split().str[0].isin(prefixes)]
        context = f"There are {codes.nunique()} distinct courses with reviews in {scope}."
    elif stat == "count_profs":
        context = f"There are {df['prof_id'].nunique()} professors with RateMyProfessors profiles in {scope}."
    else:
        rated = df[df["rmp_num_ratings"] >= 1]
        if rated.empty:
            return {"kind": "stats", "answer": f"No rating data found for {scope}.", "professors": []}
        context = (f"The average professor rating in {scope} is "
                   f"{rated['rmp_avg_rating'].mean():.2f}/5.0, across {len(rated)} rated professors.")
    answer = _synthesize(query, context, docs=None, hint="State the figure directly and briefly.")
    return {"kind": "stats", "answer": answer, "professors": []}
