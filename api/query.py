import datetime
import json
import logging
import pathlib
import re

import anthropic
import pandas as pd
import yaml
from fastapi import APIRouter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

router = APIRouter()
log = logging.getLogger("proftalk")

_settings = yaml.safe_load(pathlib.Path("settings.yaml").read_text()) or {}
ARTIFACTS_DIR = pathlib.Path(_settings["artifacts_dir"])
VECTOR_DB_DIR = pathlib.Path(_settings["vector_db_dir"])
INTENT_MODEL = _settings.get("intent_model", "claude-haiku-4-5-20251001")
SYNTHESIS_MODEL = _settings.get("synthesis_model", "claude-haiku-4-5-20251001")
RANKING_MIN_REVIEWS = int(_settings.get("ranking_min_reviews", 20))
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
_professors = pd.read_csv(ARTIFACTS_DIR / "professors.csv")
_excluded_prof_ids: set[str] = set(_settings.get("excluded_prof_ids") or [])
if _excluded_prof_ids:
    _professors = _professors[~_professors["prof_id"].isin(_excluded_prof_ids)]
    _chroma_col = _db._collection
    for _pid in _excluded_prof_ids:
        _existing = _chroma_col.get(where={"prof_id": {"$eq": _pid}}, include=[])
        if _existing["ids"]:
            _chroma_col.delete(ids=_existing["ids"])

def _merge_duplicate_profs(df: pd.DataFrame) -> pd.DataFrame:
    """Merge rows where two RMP profiles share the same full name (cross-dept duplicates).
    Keeps the dominant profile's prof_id/department; combines num_ratings and
    weighted-averages all score columns."""
    _WEIGHTED = ["rmp_avg_rating", "rmp_avg_difficulty", "rmp_pct_would_take_again",
                 "avg_clarity", "avg_helpfulness"]
    df = df.copy()
    df["_full"] = df["first_name"] + " " + df["last_name"]
    singles = df[~df.duplicated("_full", keep=False)].drop(columns=["_full"])
    dupes = df[df.duplicated("_full", keep=False)]
    merged = []
    for _, group in dupes.groupby("_full"):
        dom = group.loc[group["rmp_num_ratings"].idxmax()].copy()
        total = group["rmp_num_ratings"].sum()
        dom["rmp_num_ratings"] = total
        if total > 0:
            for col in _WEIGHTED:
                if col in group.columns:
                    dom[col] = (group[col] * group["rmp_num_ratings"]).sum() / total
        merged.append(dom)
    if not merged:
        return singles
    return pd.concat([singles, pd.DataFrame(merged)], ignore_index=True).drop(columns=["_full"], errors="ignore")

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
def _build_dept_prefix_map() -> dict[str, set[str]]:
    _merged = _reviews_df.merge(_professors[["prof_id", "department"]], on="prof_id", how="inner")
    _merged["_dept_lower"] = _merged["department"].str.lower()
    total_by_prefix = _merged.groupby("_prefix").size()
    dept_prefix = _merged.groupby(["_dept_lower", "_prefix"]).size()
    result: dict[str, set[str]] = {}
    for (dept, prefix), count in dept_prefix.items():
        if count / total_by_prefix[prefix] > DEPT_PREFIX_THRESHOLD:
            result.setdefault(dept, set()).add(prefix)
    return result

_dept_prefix_map: dict[str, set[str]] = _build_dept_prefix_map()

INTENT_SYSTEM = """\
Classify a question about McMaster professors. Reply with valid JSON only, no markdown.

Fields:
- kind: "semantic" | "ranking" | "lookup" | "disambig" | "comparison" | "off_topic"
  - semantic: teaching style, personality, clarity, helpfulness, course quality/experience, attendance policy, OR any question that names a specific professor
  - ranking: ONLY for metric-based superlatives with no specific prof or course named — highest/lowest RMP rating, easiest/hardest marker, who to avoid across a department
  - lookup: ONLY when asking WHO TEACHES a specific course code
  - disambig: professor referred to by last name only with no first name given
  - comparison: asking which of two or more named professors is better, worse, or how they differ
  - off_topic: completely unrelated to McMaster professors or courses (cooking, sports, other universities, etc.) — questions about McMaster course tools or systems (e.g. CalcCheck) are semantic, not off_topic
- target: "courses" | "professors" — "courses" when the question is about courses or classes (e.g. "hardest courses", "easiest classes"), "professors" when about people (e.g. "worst professor", "best marker")
- department: lowercase department name if clearly stated, else null
- prof_last_name: last name of a mentioned professor (only if it is clearly the last name), else null
- prof_first_name: first name if a professor is referred to by first name only OR as part of a full name, else null
- course_code: normalized course code if mentioned (e.g. "COMPSCI 2XC3"), else null
- semantic_query: rephrase for embedding search, expand abbreviations
- rank_by: "rating" | "difficulty" | "count" — use "difficulty" for easiest/hardest marker, "count" for most/fewest reviews, else "rating"
- rank_direction: "top" | "bottom" — "top" = best/highest/easiest/most, "bottom" = worst/lowest/hardest/fewest/avoid
- course_level: 1|2|3|4 if a specific year (e.g. "first year", "second year") is mentioned, else null
- course_prefix: uppercase McMaster course code prefix when the department maps clearly to one (e.g. "SFWRENG" for software engineering, "COMPSCI" for computer science/CS, "MATH" for mathematics, "PHYSICS" for physics, "COMMERCE" for business/commerce), null if unclear. Set for both professor and course ranking queries.
- comparison_profs: when kind is "comparison", list of exactly the names as given (e.g. ["Kahl", "Emil"] or ["Scott", "Maccio"]), else null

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
Do not say "based on the data" or "according to reviews" — just answer."""


class QueryRequest(BaseModel):
    query: str


@router.post("/query")
async def query(req: QueryRequest):
    log.info("query: %s", req.query)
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

    if kind == "off_topic":
        return {"kind": "off_topic", "answer": "I can only answer questions about McMaster University professors and courses.", "professors": []}

    if kind == "comparison":
        return _handle_comparison(req.query, intent)

    if kind == "ranking" and not intent.get("course_code"):
        if intent.get("target") == "courses":
            return _handle_course_ranking(req.query, intent)
        return _handle_ranking(req.query, intent)

    if kind == "lookup" and intent.get("course_code"):
        return _handle_lookup(req.query, intent["course_code"])

    # Full-name match: catches post-disambig queries like "Tell me about Lydia Chen in ..."
    query_lower = req.query.lower()
    full_name_matches = [row for name, row in _prof_by_full_name.items() if name in query_lower]
    if len(full_name_matches) == 1:
        return _handle_single_prof(req.query, intent, full_name_matches[0])

    last_name = (intent.get("prof_last_name") or "").strip().lower()
    if last_name:
        matches = _professors[_professors["last_name"].str.lower() == last_name]
        if len(matches) == 1:
            return _handle_single_prof(req.query, intent, matches.iloc[0])
        if len(matches) > 1:
            return _disambig_response(last_name, matches)

    first_name = (intent.get("prof_first_name") or "").strip().lower()
    if first_name and not last_name:
        first_matches = _professors[_professors["first_name"].str.lower() == first_name]
        if len(first_matches) == 1:
            return _handle_single_prof(req.query, intent, first_matches.iloc[0])
        if len(first_matches) > 1:
            return _disambig_response(first_name, first_matches)

    return _handle_semantic(req.query, intent)


def _rerank(query: str, docs: list, top_n: int) -> list:
    if len(docs) <= top_n:
        return docs
    pairs = [(query, doc.page_content) for doc in docs]
    scores = _reranker.predict(pairs)
    return [doc for _, doc in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)[:top_n]]


def _extract_intent(query: str) -> dict:
    msg = _client.messages.create(
        model=INTENT_MODEL,
        max_tokens=INTENT_MAX_TOKENS,
        system=INTENT_SYSTEM,
        messages=[{"role": "user", "content": query}],
    )
    text = msg.content[0].text.strip()
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        text = m.group(0)
    try:
        return json.loads(text)
    except Exception:
        return {"kind": "semantic", "semantic_query": query}


def _expand_partial_code(code: str) -> list[str]:
    if code in _course_codes:
        return [code]
    normalized = code.upper().replace(" ", "")
    matches = [c for c in _course_codes if c.replace(" ", "") == normalized or c.replace(" ", "").endswith(normalized)]
    if not matches:
        # Haiku may prefix a wrong department — strip it and try just the numeric suffix
        m = re.search(r'(\d\w+)$', normalized)
        if m:
            suffix = m.group(1)
            matches = [c for c in _course_codes if c.replace(" ", "").endswith(suffix)]
    return matches


def _handle_semantic(query: str, intent: dict) -> dict:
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

    where = {"aspect": "teaching"}
    if dept:
        where = {"$and": [{"aspect": {"$eq": "teaching"}}, {"department": {"$eq": dept}}]}

    try:
        docs = _db.similarity_search(search_q, k=RETRIEVAL_K, filter=where)
    except Exception:
        docs = _db.similarity_search(search_q, k=RETRIEVAL_K, filter={"aspect": "teaching"})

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
    answer = _synthesize(query, context, docs)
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



def _handle_single_prof(query: str, intent: dict, prof_row: pd.Series) -> dict:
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
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    answer = _synthesize(query, context, docs)
    return {"kind": "semantic", "answer": answer, "professors": _unique_profs(docs, limit=SINGLE_PROF_LIMIT)}


def _handle_course_ranking(query: str, intent: dict) -> dict:
    dept = (intent.get("department") or "").strip().lower()
    rank_direction = intent.get("rank_direction") or "bottom"
    course_level = intent.get("course_level")
    course_prefix = (intent.get("course_prefix") or "").strip().upper()
    using_prefix = bool(course_prefix)

    if course_prefix:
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

    def _regret(s: pd.Series) -> float:
        valid = s.dropna()
        if len(valid) < COURSE_RANK_MIN_RETAKE:
            return 0.5
        return float((valid == 0).sum() / len(valid))

    course_stats = (
        merged.groupby("course_code")
        .agg(
            num_reviews=("review_id", "count"),
            avg_difficulty=("difficulty_rating", "mean"),
            avg_clarity=("clarity_rating", "mean"),
            pct_no_retake=("would_take_again", _regret),
        )
        .reset_index()
    )
    course_stats = course_stats[course_stats["num_reviews"] >= MIN_COURSE_REVIEWS]
    course_stats = course_stats[course_stats["avg_difficulty"].notna()]
    course_stats = course_stats[course_stats["course_code"].isin(_course_codes)]

    if course_prefix:
        course_stats = course_stats[
            course_stats["course_code"].str.split().str[0] == course_prefix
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
    def _norm(col: pd.Series) -> pd.Series:
        mn, mx = col.min(), col.max()
        return (col - mn) / (mx - mn + 1e-9)

    course_stats["score"] = (
        _norm(course_stats["avg_difficulty"]) * COURSE_RANK_DIFFICULTY_W
        + (1 - _norm(course_stats["avg_clarity"])) * COURSE_RANK_CLARITY_W
        + _norm(course_stats["pct_no_retake"]) * COURSE_RANK_REGRET_W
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


def _resolve_prof_name(name: str, course_code: str = None) -> pd.Series | dict:
    """Returns a professor row or a disambig/error dict.
    course_code is used to break ties when a name is ambiguous."""
    name = name.strip()
    if name.lower() in _prof_by_full_name:
        return _prof_by_full_name[name.lower()]
    parts = name.split()
    last = parts[-1].lower()
    first = parts[0].lower()
    last_matches = _professors[_professors["last_name"].str.lower() == last]
    first_matches = _professors[_professors["first_name"].str.lower() == first]

    def _narrow_by_course(matches: pd.DataFrame) -> pd.DataFrame:
        if not course_code or matches.empty:
            return matches
        taught = set(_reviews_df[_reviews_df["course_code"] == course_code]["prof_id"].astype(str))
        narrowed = matches[matches["prof_id"].astype(str).isin(taught)]
        if not narrowed.empty:
            return narrowed
        # Fall back to prefix (e.g. "COMPSCI" from "COMPSCI 2LC3") so that "sam" still
        # resolves to Sam Scott even when he doesn't teach the exact course being compared.
        prefix = course_code.split()[0] if " " in course_code else ""
        if prefix:
            prefix_taught = set(
                _reviews_df[_reviews_df["_prefix"] == prefix]["prof_id"].astype(str)
            )
            narrowed_prefix = matches[matches["prof_id"].astype(str).isin(prefix_taught)]
            if not narrowed_prefix.empty:
                return narrowed_prefix
        return matches

    if len(last_matches) == 1:
        return last_matches.iloc[0]
    if len(first_matches) == 1:
        return first_matches.iloc[0]
    # Both ambiguous — try narrowing by course before giving up
    for candidates, label in [(last_matches, last), (first_matches, first)]:
        if len(candidates) > 1:
            narrowed = _narrow_by_course(candidates)
            if len(narrowed) == 1:
                return narrowed.iloc[0]
    if len(last_matches) > 1:
        return _disambig_response(last, last_matches)
    if len(first_matches) > 1:
        return _disambig_response(first, first_matches)
    return {"kind": "error", "answer": f"No professor found matching '{name}'.", "professors": []}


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


def _handle_ranking(query: str, intent: dict) -> dict:
    dept = (intent.get("department") or "").strip().lower()
    rank_by = intent.get("rank_by") or "rating"
    rank_direction = intent.get("rank_direction") or "top"
    ascending = rank_direction == "bottom"
    course_level = intent.get("course_level")

    course_prefix = (intent.get("course_prefix") or "").strip().upper()

    df = _professors.copy()
    if course_prefix:
        # Use course activity to define "CS prof", not RMP department label.
        # Includes cross-dept professors who predominantly teach that prefix.
        prefix_prof_ids = set(
            _reviews_df[
                (_reviews_df["_date"] >= _cutoff) &
                (_reviews_df["course_code"].str.split().str[0] == course_prefix) &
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


def _disambig_response(last_name: str, matches: pd.DataFrame) -> dict:
    options = [
        {
            "name": f"{r['first_name']} {r['last_name']}",
            "department": r.get("department") or "",
            "rmp_rating": round(float(r["rmp_avg_rating"]), 1),
            "rmp_num_ratings": int(r["rmp_num_ratings"]),
        }
        for _, r in matches.head(DISAMBIG_MAX_OPTIONS).iterrows()
    ]
    return {
        "kind": "disambig",
        "answer": f"Found {len(matches)} professors with the last name {last_name.capitalize()} — which did you mean?",
        "disambig_options": options,
    }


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
        system=system,
        messages=[{"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"}],
    )
    return msg.content[0].text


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
