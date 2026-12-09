import hashlib
import json
import pathlib
import shutil

import pandas as pd
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer
from tqdm import tqdm

from pipeline.common import load_settings

_settings = load_settings()
EMBEDDING_MODEL: str = _settings.get("embedding_model", "sentence-transformers/all-mpnet-base-v2")
MIN_COURSE_REVIEWS: int = int(_settings.get("min_course_reviews", 3))
RECENCY_YEARS: int = int(_settings.get("recency_years", 3))
TEACHING_SAMPLE_N: int = int(_settings.get("teaching_sample_n", 20))
GRADING_SAMPLE_N: int = int(_settings.get("grading_sample_n", 20))
PROF_COURSE_SAMPLE_N: int = int(_settings.get("prof_course_sample_n", 15))
COURSE_INFO_SAMPLE_N: int = int(_settings.get("course_info_sample_n", 20))
EMBED_BATCH_SIZE: int = int(_settings.get("embed_batch_size", 500))
# all-mpnet-base-v2 truncates at 384 word-pieces. Cap each emitted chunk's content
# below that (leaving margin for the model's special tokens) so the WHOLE chunk is
# embedded — no review text is silently dropped before the vector is computed.
CHUNK_MAX_TOKENS: int = int(_settings.get("chunk_max_tokens", 350))


def _safe_float(val) -> float:
    try:
        return float(val) if pd.notna(val) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _safe_int(val) -> int:
    try:
        return int(val) if pd.notna(val) else 0
    except (TypeError, ValueError):
        return 0


def _balanced_sample(df: pd.DataFrame, n: int, rating_col: str) -> pd.DataFrame:
    df = df.dropna(subset=["comment", rating_col])
    if "date" in df.columns:
        cutoff = pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=RECENCY_YEARS)
        dates = pd.to_datetime(df["date"], errors="coerce", utc=True, format="mixed")
        recent = df[dates >= cutoff]
        if len(recent) >= max(3, n // 2):
            df = recent
    if len(df) <= n:
        return df
    half = n // 2
    top = df.nlargest(half, rating_col)
    bottom = df.nsmallest(n - half, rating_col)
    return pd.concat([top, bottom]).drop_duplicates(subset=["comment"])


def _clip(text, max_chars: int) -> str:
    """Trim very long free text so a single review/description can't blow the chunk's
    token budget (and silently get truncated at embed time). Rare; most are short."""
    s = str(text or "").strip()
    return s if len(s) <= max_chars else s[:max_chars].rsplit(" ", 1)[0] + "…"


def _review_lines(df: pd.DataFrame) -> list[str]:
    """One formatted line per review (quote + optional grade + optional month/year)."""
    lines = []
    for _, r in df.iterrows():
        comment = _clip(r["comment"], 500)
        grade = f" [grade: {r['grade']}]" if pd.notna(r.get("grade")) else ""
        when = ""
        if pd.notna(r.get("date")):
            try:
                when = f" [{pd.to_datetime(str(r['date']).replace(' UTC', '')).strftime('%B %Y')}]"
            except Exception:
                pass
        lines.append(f'"{comment}"{grade}{when}')
    return lines


def _chunk_docs(header: str, lines: list[str], base_meta: dict, doc_id_base: str,
                tok) -> list[Document]:
    """Emit Documents that each repeat `header` and pack as many review `lines` as fit
    under CHUNK_MAX_TOKENS, so every chunk is embedded in full. doc_ids get a _c{i}
    suffix; metadata is shared (plus a `chunk` index). A doc with no lines still emits
    one header-only chunk."""
    header_tokens = len(tok.encode(header, add_special_tokens=False))
    budget = max(20, CHUNK_MAX_TOKENS - header_tokens)

    docs: list[Document] = []
    cur: list[str] = []
    cur_tokens = 0

    def emit():
        nonlocal cur, cur_tokens
        idx = len(docs)
        content = header if not cur else header + "\n" + "\n".join(cur)
        docs.append(Document(
            page_content=content,
            metadata={**base_meta, "doc_id": f"{doc_id_base}_c{idx}", "chunk": idx},
        ))
        cur, cur_tokens = [], 0

    for line in lines:
        lt = len(tok.encode(line, add_special_tokens=False))
        if cur and cur_tokens + lt > budget:
            emit()
        cur.append(line)
        cur_tokens += lt
    emit()
    return docs


def _build_professor_docs(prof: pd.Series, prof_reviews: pd.DataFrame, tok) -> list[Document]:
    pid = prof["prof_id"]
    name = f"{prof['first_name']} {prof['last_name']}"
    dept = str(prof.get("department") or "")

    base_meta = {
        "prof_id": str(pid),
        "name": name,
        "department": dept.lower(),
        "rmp_rating": _safe_float(prof.get("rmp_avg_rating")),
        "rmp_difficulty": _safe_float(prof.get("rmp_avg_difficulty")),
        "rmp_num_ratings": _safe_int(prof.get("rmp_num_ratings")),
        "avg_clarity": _safe_float(prof.get("avg_clarity")),
        "avg_helpfulness": _safe_float(prof.get("avg_helpfulness")),
        "would_take_again": _safe_float(prof.get("rmp_pct_would_take_again")),
        "mandatory_attendance": _safe_float(prof.get("pct_mandatory_attendance")),
        "source": "ratemyprofessors",
    }

    tags = _clip(" · ".join(filter(None, prof_reviews["rating_tags"].dropna().unique())), 200)

    teaching = _balanced_sample(prof_reviews, TEACHING_SAMPLE_N, "clarity_rating")
    grading = _balanced_sample(prof_reviews, GRADING_SAMPLE_N, "helpfulness_rating")

    docs = []
    docs += _chunk_docs(
        f"Professor {name} — {dept} — teaching style\nTags: {tags}\n\nStudent reviews:",
        _review_lines(teaching),
        {**base_meta, "aspect": "teaching"}, f"rmp_{pid}_teaching", tok,
    )
    docs += _chunk_docs(
        f"Professor {name} — {dept} — grading and workload\nTags: {tags}\n\nStudent reviews:",
        _review_lines(grading),
        {**base_meta, "aspect": "grading"}, f"rmp_{pid}_grading", tok,
    )
    return docs


def _build_prof_course_docs(prof: pd.Series, prof_reviews: pd.DataFrame,
                            courses: pd.DataFrame, tok) -> list[Document]:
    pid = prof["prof_id"]
    name = f"{prof['first_name']} {prof['last_name']}"
    dept = str(prof.get("department") or "")
    docs = []

    for course_code, group in prof_reviews.groupby("course_code"):
        if len(group) < MIN_COURSE_REVIEWS:
            continue

        retired = course_code not in courses.index
        course_info = "\n[RETIRED COURSE — no longer offered at McMaster]" if retired else ""
        if course_code in courses.index:
            c = courses.loc[course_code]
            antireqs = "; ".join(filter(None, [
                str(c.get("antirequisites") or ""),
                (f"{c['antirequisites_dead']} (retired)" if pd.notna(c.get("antirequisites_dead")) else ""),
            ])) or "None"
            course_info = (
                f"\nCourse: {c['title']}"
                f"\nDescription: {_clip(c['description'], 500)}"
                f"\nPrerequisites: {c.get('prerequisites') or 'None'}"
                + (f"\nRetired prerequisites: {c['prerequisites_dead']}" if pd.notna(c.get("prerequisites_dead")) else "")
                + f"\nAntirequisites: {antireqs}"
            )

        lines = _review_lines(_balanced_sample(group, PROF_COURSE_SAMPLE_N, "helpfulness_rating"))
        header = (
            f"Professor {name} teaching {course_code} — {dept}{course_info}\n\n"
            f"What students say about {name} for {course_code}:"
        )
        meta = {
            "prof_id": str(pid),
            "name": name,
            "department": dept.lower(),
            "course_code": course_code,
            "rmp_rating": _safe_float(prof.get("rmp_avg_rating")),
            "num_ratings": len(group),
            "aspect": "course",
            "source": "ratemyprofessors",
        }
        docs += _chunk_docs(header, lines, meta, f"rmp_{pid}_{str(course_code).replace(' ', '_')}", tok)

    return docs


def _build_course_docs(reviews: pd.DataFrame, courses: pd.DataFrame, tok) -> list[Document]:
    docs = []

    for course_code, group in reviews.groupby("course_code"):
        if course_code not in courses.index:
            continue

        c = courses.loc[course_code]
        if not bool(c["has_reviews"]):
            continue

        lines = _review_lines(_balanced_sample(group, COURSE_INFO_SAMPLE_N, "helpfulness_rating"))

        antireqs = "; ".join(filter(None, [
            str(c.get("antirequisites") or ""),
            (f"{c['antirequisites_dead']} (retired)" if pd.notna(c.get("antirequisites_dead")) else ""),
        ])) or "None"

        header = (
            f"Course: {c['title']} ({course_code})\n"
            f"Description: {_clip(c['description'], 500)}\n"
            f"Prerequisites: {c.get('prerequisites') or 'None'}\n"
            + (f"Retired prerequisites: {c['prerequisites_dead']}\n" if pd.notna(c.get("prerequisites_dead")) else "")
            + f"Antirequisites: {antireqs}\n\n"
            f"What students say about this course:"
        )
        meta = {
            "course_code": course_code,
            "title": str(c["title"] or ""),
            "units": _safe_float(c.get("units")),
            "aspect": "course_info",
            "source": "course_registry",
        }
        docs += _chunk_docs(header, lines, meta, f"course_{str(course_code).replace(' ', '_')}", tok)

    return docs


def build_documents(artifacts_dir: pathlib.Path) -> list[Document]:
    professors = pd.read_csv(artifacts_dir / "professors.csv")
    reviews = pd.read_csv(artifacts_dir / "reviews.csv")
    courses = pd.read_csv(artifacts_dir / "courses.csv").set_index("course_code")

    tok = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

    reviews_by_prof = {
        pid: group for pid, group in reviews.groupby("prof_id")
    }

    all_docs: list[Document] = []

    for _, prof in tqdm(professors.iterrows(), total=len(professors), desc="Building docs", unit="prof"):
        if not _safe_int(prof.get("rmp_num_ratings")):
            continue
        prof_reviews = reviews_by_prof.get(prof["prof_id"], pd.DataFrame())
        if prof_reviews.empty:
            continue
        all_docs.extend(_build_professor_docs(prof, prof_reviews, tok))
        all_docs.extend(_build_prof_course_docs(prof, prof_reviews, courses, tok))

    all_docs.extend(_build_course_docs(reviews, courses, tok))
    print(f"Built {len(all_docs)} documents")
    return all_docs


def content_hash(doc: Document) -> str:
    """Fingerprint of everything that ends up in the store for this doc (text + metadata)."""
    meta = {k: v for k, v in doc.metadata.items() if k != "content_hash"}
    payload = doc.page_content + "\x00" + json.dumps(meta, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()


def make_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True})


def sync_vector_store(docs: list[Document], vector_db_dir: pathlib.Path, embeddings=None,
                      batch_size: int = EMBED_BATCH_SIZE) -> dict:
    """Make the Chroma store at vector_db_dir hold exactly `docs`, re-embedding only what changed:
    new or changed docs (by content hash) are upserted, docs no longer produced are deleted."""
    seen: set[str] = set()
    for d in docs:
        d.metadata["content_hash"] = content_hash(d)
        if d.metadata["doc_id"] in seen:
            raise ValueError(f"duplicate doc_id {d.metadata['doc_id']}")
        seen.add(d.metadata["doc_id"])

    db = Chroma(persist_directory=str(vector_db_dir), embedding_function=embeddings or make_embeddings())
    existing = db.get(include=["metadatas"])
    have = {i: (m or {}).get("content_hash") for i, m in zip(existing["ids"], existing["metadatas"])}

    # Stores built before content hashing: hash what's stored, so identical docs aren't re-embedded.
    unhashed = [i for i, h in have.items() if h is None]
    backfill_ids, backfill_meta = [], []
    for i in range(0, len(unhashed), batch_size):
        got = db.get(ids=unhashed[i:i + batch_size], include=["documents", "metadatas"])
        for doc_id, text, meta in zip(got["ids"], got["documents"], got["metadatas"]):
            h = content_hash(Document(page_content=text or "", metadata=meta or {}))
            have[doc_id] = h
            backfill_ids.append(doc_id)
            backfill_meta.append({**(meta or {}), "content_hash": h})

    upsert = [d for d in docs if have.get(d.metadata["doc_id"]) != d.metadata["content_hash"]]
    delete = [i for i in have if i not in seen]
    stats = {"docs": len(docs), "unchanged": len(docs) - len(upsert),
             "added": sum(1 for d in upsert if d.metadata["doc_id"] not in have),
             "updated": sum(1 for d in upsert if d.metadata["doc_id"] in have), "deleted": len(delete)}
    print(f"Vector store sync: {stats}")

    upsert_ids = {d.metadata["doc_id"] for d in upsert}
    keep = [(i, m) for i, m in zip(backfill_ids, backfill_meta) if i in seen and i not in upsert_ids]
    for i in range(0, len(keep), batch_size):  # record hashes on unchanged legacy docs (no re-embedding)
        chunk = keep[i:i + batch_size]
        db._collection.update(ids=[c[0] for c in chunk], metadatas=[c[1] for c in chunk])
    stats["hash_backfilled"] = len(keep)

    for i in range(0, len(delete), batch_size):
        db.delete(ids=delete[i:i + batch_size])
    for i in tqdm(range(0, len(upsert), batch_size), desc="Embedding changed docs", unit="batch",
                  disable=not upsert):
        batch = upsert[i:i + batch_size]
        ids = [d.metadata["doc_id"] for d in batch]
        stale = [x for x in ids if x in have]
        if stale:
            db.delete(ids=stale)  # replace changed docs
        db.add_documents(documents=batch, ids=ids)
    return stats


def build_vector_store(artifacts_dir: pathlib.Path, vector_db_dir: pathlib.Path, full: bool = False) -> dict:
    """Bring the vector store in line with the artifacts. full=True wipes it and re-embeds everything."""
    docs = build_documents(artifacts_dir)
    if full and vector_db_dir.exists():
        shutil.rmtree(vector_db_dir)
    stats = sync_vector_store(docs, vector_db_dir)
    print(f"Vector store at {vector_db_dir} now holds {len(docs)} documents")
    return stats
