import json
import pathlib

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
_client = anthropic.Anthropic()

INTENT_SYSTEM = """\
Classify a question about McMaster professors. Reply with valid JSON only.

Fields:
- kind: "semantic" | "ranking" | "lookup" | "disambig"
  - semantic: teaching style, personality, clarity, helpfulness
  - ranking: top/best/worst/highest/lowest rated, easiest/hardest marker
  - lookup: who teaches a specific course code
  - disambig: professor referred to by a common last name only (e.g. "Prof Chen")
- department: lowercase department name if clearly stated, else null
- prof_last_name: last name if a specific professor is mentioned, else null
- course_code: normalized course code if mentioned (e.g. "COMPSCI 2XC3"), else null
- semantic_query: rephrase for embedding search, expand abbreviations

Example: {"kind":"semantic","department":"computer science","prof_last_name":null,"course_code":null,"semantic_query":"explains concepts clearly patient approachable computer science professor"}"""

ANSWER_SYSTEM = """\
You answer questions about McMaster University professors using student review data.
Be direct and specific. Name professors. Keep answers under 180 words.
Do not say "based on the data" or "according to reviews" — just answer."""


class QueryRequest(BaseModel):
    query: str


@router.post("/query")
async def query(req: QueryRequest):
    intent = _extract_intent(req.query)
    kind = intent.get("kind", "semantic")

    if kind == "ranking":
        return _handle_ranking(intent)

    if kind == "lookup" and intent.get("course_code"):
        return _handle_lookup(req.query, intent["course_code"])

    last_name = (intent.get("prof_last_name") or "").strip().lower()
    if last_name:
        matches = _professors[_professors["last_name"].str.lower() == last_name]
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
    try:
        return json.loads(msg.content[0].text)
    except Exception:
        return {"kind": "semantic", "semantic_query": query}


def _handle_semantic(query: str, intent: dict) -> dict:
    search_q = intent.get("semantic_query") or query
    dept = (intent.get("department") or "").strip().lower()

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
    answer = _synthesize(query, context)

    profs = _unique_profs(docs, limit=3)
    return {"kind": "semantic", "answer": answer, "professors": profs}


def _handle_lookup(query: str, course_code: str) -> dict:
    docs = _db.similarity_search(
        query, k=6,
        filter={"$and": [{"aspect": {"$eq": "course"}}, {"course_code": {"$eq": course_code}}]},
    )
    if not docs:
        return {"kind": "lookup", "answer": f"No professors found for {course_code} in the database.", "professors": []}

    context = "\n\n---\n\n".join(d.page_content for d in docs[:4])
    answer = _synthesize(query, context)
    return {"kind": "lookup", "answer": answer, "professors": _unique_profs(docs, limit=5)}


def _handle_ranking(intent: dict) -> dict:
    dept = (intent.get("department") or "").strip().lower()
    df = _professors.copy()
    if dept:
        df = df[df["department"].str.lower().str.contains(dept, na=False)]
    df = df[df["rmp_num_ratings"] >= 20].sort_values("rmp_avg_rating", ascending=False).head(5)
    profs = [
        {
            "name": f"{r['first_name']} {r['last_name']}",
            "department": r.get("department") or "",
            "rmp_rating": round(float(r["rmp_avg_rating"]), 1),
            "rmp_num_ratings": int(r["rmp_num_ratings"]),
        }
        for _, r in df.iterrows()
    ]
    scope = f" in {dept}" if dept else ""
    return {
        "kind": "ranking",
        "answer": f"Top-rated professors{scope} with at least 20 reviews:",
        "professors": profs,
    }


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


def _synthesize(query: str, context: str) -> str:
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
