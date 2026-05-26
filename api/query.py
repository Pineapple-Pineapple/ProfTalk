import json
import pathlib
import re

import anthropic
import pandas as pd
import yaml
from fastapi import APIRouter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel

router = APIRouter()

_settings = yaml.safe_load(pathlib.Path("settings.yaml").read_text()) or {}
ARTIFACTS_DIR = pathlib.Path(_settings["artifacts_dir"])
VECTOR_DB_DIR = pathlib.Path(_settings["vector_db_dir"])

_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    encode_kwargs={"normalize_embeddings": True},
)
_db = Chroma(persist_directory=str(VECTOR_DB_DIR), embedding_function=_embeddings)
_professors = pd.read_csv(ARTIFACTS_DIR / "professors.csv")
_courses = pd.read_csv(ARTIFACTS_DIR / "courses.csv")
_course_codes: set[str] = set(_courses["course_code"].dropna())
_client = anthropic.Anthropic()

INTENT_SYSTEM = """\
Classify a question about McMaster professors. Reply with valid JSON only, no markdown.

Fields:
- kind: "semantic" | "ranking" | "lookup" | "disambig" | "off_topic"
  - semantic: teaching style, personality, clarity, helpfulness, course quality/experience, attendance policy, what a course is like
  - ranking: top/best/worst/highest/lowest rated, easiest/hardest marker, who to avoid
  - lookup: ONLY when asking WHO TEACHES a specific course code (e.g. "who teaches COMPSCI 2XC3?")
  - disambig: professor referred to by a common last name only with multiple possible matches
  - off_topic: completely unrelated to McMaster professors or courses (cooking, sports, unrelated topics)
- department: lowercase department name if clearly stated, else null
- prof_last_name: last name if a specific professor is mentioned, else null
- course_code: normalized course code if mentioned (e.g. "COMPSCI 2XC3"), else null
- semantic_query: rephrase for embedding search, expand abbreviations
- rank_by: "rating" | "difficulty" — use "difficulty" for easiest/hardest marker questions, else "rating"
- rank_direction: "top" | "bottom" — use "bottom" for avoid/worst/lowest/hardest, else "top"

Example: {"kind":"semantic","department":"computer science","prof_last_name":null,"course_code":null,"semantic_query":"explains concepts clearly patient approachable computer science professor","rank_by":null,"rank_direction":null}"""

ANSWER_SYSTEM = """\
You answer questions about McMaster University professors using student review data.
Be direct and specific. Name professors. Keep answers under 180 words.
The context begins with objective RMP numeric ratings — trust those numbers even when review text sounds positive or mixed.
Many RMP reviews are sarcastic; reconcile them with the actual score.
Do not say "based on the data" or "according to reviews" — just answer."""


class QueryRequest(BaseModel):
    query: str


@router.post("/query")
async def query(req: QueryRequest):
    intent = _extract_intent(req.query)
    kind = intent.get("kind") or "semantic"

    if kind == "off_topic":
        return {"kind": "off_topic", "answer": "I can only answer questions about McMaster University professors and courses.", "professors": []}

    if kind == "ranking":
        return _handle_ranking(intent)

    if kind == "lookup" and intent.get("course_code"):
        return _handle_lookup(req.query, _resolve_course_code(intent["course_code"]))

    last_name = (intent.get("prof_last_name") or "").strip().lower()
    if last_name:
        matches = _professors[_professors["last_name"].str.lower() == last_name]
        if len(matches) == 1:
            return _handle_single_prof(req.query, intent, matches.iloc[0])
        if len(matches) > 2:
            return _disambig_response(last_name, matches)

    return _handle_semantic(req.query, intent)


def _extract_intent(query: str) -> dict:
    msg = _client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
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


def _resolve_course_code(code: str) -> str:
    if code in _course_codes:
        return code
    normalized = code.upper().replace(" ", "")
    matches = [c for c in _course_codes if c.replace(" ", "") == normalized or c.replace(" ", "").endswith(normalized)]
    if len(matches) == 1:
        return matches[0]
    return code


def _handle_semantic(query: str, intent: dict) -> dict:
    search_q = intent.get("semantic_query") or query
    dept = (intent.get("department") or "").strip().lower()
    course_code = (intent.get("course_code") or "").strip()

    if course_code:
        return _handle_course_query(query, search_q, _resolve_course_code(course_code))

    where = {"aspect": "teaching"}
    if dept:
        where = {"$and": [{"aspect": {"$eq": "teaching"}}, {"department": {"$eq": dept}}]}

    try:
        docs = _db.similarity_search(search_q, k=5, filter=where)
    except Exception:
        docs = _db.similarity_search(search_q, k=5, filter={"aspect": "teaching"})

    if not docs:
        return {"kind": "error", "answer": "No results found for that question."}

    context = "\n\n---\n\n".join(d.page_content for d in docs[:4])
    answer = _synthesize(query, context, docs)
    return {"kind": "semantic", "answer": answer, "professors": _unique_profs(docs, limit=3)}


def _handle_course_query(query: str, search_q: str, course_code: str) -> dict:
    normalized = course_code.upper().replace(" ", "")
    if course_code in _course_codes:
        target_codes = [course_code]
    else:
        target_codes = [c for c in _course_codes if c.replace(" ", "") == normalized or c.replace(" ", "").endswith(normalized)]

    if not target_codes:
        return {"kind": "semantic", "answer": f"No review data found for {course_code}.", "professors": []}

    docs: list = []
    for code in target_codes[:5]:
        for aspect in ("course_info", "course"):
            docs.extend(_db.similarity_search(
                search_q, k=3,
                filter={"$and": [{"aspect": {"$eq": aspect}}, {"course_code": {"$eq": code}}]},
            ))

    if not docs:
        return {"kind": "semantic", "answer": f"No review data found for {course_code}.", "professors": []}

    context = "\n\n---\n\n".join(d.page_content for d in docs[:4])
    answer = _synthesize(query, context, docs)
    return {"kind": "semantic", "answer": answer, "professors": _unique_profs(docs, limit=3)}


def _handle_lookup(query: str, course_code: str) -> dict:
    docs = _db.similarity_search(
        query, k=6,
        filter={"$and": [{"aspect": {"$eq": "course"}}, {"course_code": {"$eq": course_code}}]},
    )
    if not docs:
        return {"kind": "lookup", "answer": f"No professors found for {course_code} in the database.", "professors": []}

    context = "\n\n---\n\n".join(d.page_content for d in docs[:4])
    answer = _synthesize(query, context, docs)
    return {"kind": "lookup", "answer": answer, "professors": _unique_profs(docs, limit=5)}


def _handle_single_prof(query: str, intent: dict, prof_row: pd.Series) -> dict:
    prof_name = f"{prof_row['first_name']} {prof_row['last_name']}"
    docs = _db.similarity_search(
        query, k=6,
        filter={"name": {"$eq": prof_name}},
    )
    if not docs:
        return {"kind": "semantic", "answer": f"No review data found for {prof_name}.", "professors": []}

    context = "\n\n---\n\n".join(d.page_content for d in docs[:4])
    answer = _synthesize(query, context, docs)
    return {"kind": "semantic", "answer": answer, "professors": _unique_profs(docs, limit=1)}


def _handle_ranking(intent: dict) -> dict:
    dept = (intent.get("department") or "").strip().lower()
    rank_by = intent.get("rank_by") or "rating"
    rank_direction = intent.get("rank_direction") or "top"
    ascending = rank_direction == "bottom"

    df = _professors.copy()
    if dept:
        df = df[df["department"].str.lower().str.contains(dept, na=False)]
    df = df[df["rmp_num_ratings"] >= 20]

    scope = f" in {dept}" if dept else ""

    if rank_by == "difficulty":
        diff_ascending = rank_direction != "bottom"
        df = df.sort_values("rmp_avg_difficulty", ascending=diff_ascending).head(5)
        label = "Easiest" if diff_ascending else "Hardest"
        answer = f"{label} markers{scope} (by difficulty rating):"
    else:
        df = df.sort_values("rmp_avg_rating", ascending=ascending).head(5)
        if ascending:
            answer = f"Lowest-rated professors{scope} (with at least 20 reviews):"
        else:
            answer = f"Top-rated professors{scope} with at least 20 reviews:"

    profs = [
        {
            "name": f"{r['first_name']} {r['last_name']}",
            "department": r.get("department") or "",
            "rmp_rating": round(float(r["rmp_avg_rating"]), 1),
            "rmp_num_ratings": int(r["rmp_num_ratings"]),
        }
        for _, r in df.iterrows()
    ]
    return {"kind": "ranking", "answer": answer, "professors": profs}


def _disambig_response(last_name: str, matches: pd.DataFrame) -> dict:
    options = [
        {
            "name": f"{r['first_name']} {r['last_name']}",
            "department": r.get("department") or "",
            "rmp_rating": round(float(r["rmp_avg_rating"]), 1),
            "rmp_num_ratings": int(r["rmp_num_ratings"]),
        }
        for _, r in matches.head(5).iterrows()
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


def _synthesize(query: str, context: str, docs=None) -> str:
    if docs:
        header = _rating_header(docs)
        if header:
            context = header + "\n\n---\n\n" + context
    msg = _client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=400,
        system=ANSWER_SYSTEM,
        messages=[{"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"}],
    )
    return msg.content[0].text


def _unique_profs(docs, limit: int) -> list[dict]:
    seen: set[str] = set()
    result = []
    for doc in docs:
        name = doc.metadata.get("name")
        if not name or name in seen:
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
