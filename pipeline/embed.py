import pathlib
import shutil

import pandas as pd
import yaml
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from tqdm import tqdm

_settings = yaml.safe_load(pathlib.Path("settings.yaml").read_text()) or {}
EMBEDDING_MODEL: str = _settings.get("embedding_model", "sentence-transformers/all-mpnet-base-v2")
MIN_COURSE_REVIEWS: int = int(_settings.get("min_course_reviews", 3))
RECENCY_YEARS: int = int(_settings.get("recency_years", 3))
TEACHING_SAMPLE_N: int = int(_settings.get("teaching_sample_n", 20))
GRADING_SAMPLE_N: int = int(_settings.get("grading_sample_n", 20))
PROF_COURSE_SAMPLE_N: int = int(_settings.get("prof_course_sample_n", 15))
COURSE_INFO_SAMPLE_N: int = int(_settings.get("course_info_sample_n", 20))
EMBED_BATCH_SIZE: int = int(_settings.get("embed_batch_size", 500))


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


def _format_reviews(df: pd.DataFrame) -> str:
    lines = []
    for _, r in df.iterrows():
        grade = f" [grade: {r['grade']}]" if pd.notna(r.get("grade")) else ""
        when = ""
        if pd.notna(r.get("date")):
            try:
                when = f" [{pd.to_datetime(str(r['date']).replace(' UTC', '')).strftime('%B %Y')}]"
            except Exception:
                pass
        lines.append(f'"{r["comment"]}"{grade}{when}')
    return "\n".join(lines)


def _build_professor_docs(
    prof: pd.Series,
    prof_reviews: pd.DataFrame,
) -> list[Document]:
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

    tags = " · ".join(filter(None, prof_reviews["rating_tags"].dropna().unique()))

    teaching = _balanced_sample(prof_reviews, TEACHING_SAMPLE_N, "clarity_rating")
    grading = _balanced_sample(prof_reviews, GRADING_SAMPLE_N, "helpfulness_rating")

    return [
        Document(
            page_content=(
                f"Professor {name} — {dept} — teaching style\n"
                f"Tags: {tags}\n\n"
                f"Student reviews:\n{_format_reviews(teaching)}"
            ),
            metadata={**base_meta, "aspect": "teaching", "doc_id": f"rmp_{pid}_teaching"},
        ),
        Document(
            page_content=(
                f"Professor {name} — {dept} — grading and workload\n"
                f"Tags: {tags}\n\n"
                f"Student reviews:\n{_format_reviews(grading)}"
            ),
            metadata={**base_meta, "aspect": "grading", "doc_id": f"rmp_{pid}_grading"},
        ),
    ]


def _build_prof_course_docs(
    prof: pd.Series,
    prof_reviews: pd.DataFrame,
    courses: pd.DataFrame,
) -> list[Document]:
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
                f"\nDescription: {c['description']}"
                f"\nPrerequisites: {c.get('prerequisites') or 'None'}"
                + (f"\nRetired prerequisites: {c['prerequisites_dead']}" if pd.notna(c.get("prerequisites_dead")) else "")
                + f"\nAntirequisites: {antireqs}"
            )

        reviews_text = _format_reviews(_balanced_sample(group, PROF_COURSE_SAMPLE_N, "helpfulness_rating"))

        doc_id = f"rmp_{pid}_{str(course_code).replace(' ', '_')}"
        docs.append(Document(
            page_content=(
                f"Professor {name} teaching {course_code} — {dept}{course_info}\n\n"
                f"What students say about {name} for {course_code}:\n"
                + reviews_text
            ),
            metadata={
                "prof_id": str(pid),
                "name": name,
                "department": dept.lower(),
                "course_code": course_code,
                "rmp_rating": _safe_float(prof.get("rmp_avg_rating")),
                "num_ratings": len(group),
                "aspect": "course",
                "source": "ratemyprofessors",
                "doc_id": doc_id,
            },
        ))

    return docs


def _build_course_docs(reviews: pd.DataFrame, courses: pd.DataFrame) -> list[Document]:
    docs = []

    for course_code, group in reviews.groupby("course_code"):
        if course_code not in courses.index:
            continue

        c = courses.loc[course_code]
        if not bool(c["has_reviews"]):
            continue

        reviews_text = _format_reviews(_balanced_sample(group, COURSE_INFO_SAMPLE_N, "helpfulness_rating"))

        antireqs = "; ".join(filter(None, [
            str(c.get("antirequisites") or ""),
            (f"{c['antirequisites_dead']} (retired)" if pd.notna(c.get("antirequisites_dead")) else ""),
        ])) or "None"

        docs.append(Document(
            page_content=(
                f"Course: {c['title']} ({course_code})\n"
                f"Description: {c['description']}\n"
                f"Prerequisites: {c.get('prerequisites') or 'None'}\n"
                + (f"Retired prerequisites: {c['prerequisites_dead']}\n" if pd.notna(c.get("prerequisites_dead")) else "")
                + f"Antirequisites: {antireqs}\n\n"
                f"What students say about this course:\n"
                + reviews_text
            ),
            metadata={
                "course_code": course_code,
                "title": str(c["title"] or ""),
                "units": _safe_float(c.get("units")),
                "aspect": "course_info",
                "source": "course_registry",
                "doc_id": f"course_{str(course_code).replace(' ', '_')}",
            },
        ))

    return docs


def build_vector_store(artifacts_dir: pathlib.Path, vector_db_dir: pathlib.Path):
    professors = pd.read_csv(artifacts_dir / "professors.csv")
    reviews = pd.read_csv(artifacts_dir / "reviews.csv")
    courses = pd.read_csv(artifacts_dir / "courses.csv").set_index("course_code")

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
        all_docs.extend(_build_professor_docs(prof, prof_reviews))
        all_docs.extend(_build_prof_course_docs(prof, prof_reviews, courses))

    all_docs.extend(_build_course_docs(reviews, courses))
    print(f"Built {len(all_docs)} documents")

    if vector_db_dir.exists():
        shutil.rmtree(vector_db_dir)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    db = Chroma(
        persist_directory=str(vector_db_dir),
        embedding_function=embeddings,
    )

    ids = [d.metadata["doc_id"] for d in all_docs]
    for i in tqdm(range(0, len(all_docs), EMBED_BATCH_SIZE), desc="Embedding", unit="batch"):
        batch_docs = all_docs[i:i + EMBED_BATCH_SIZE]
        batch_ids = ids[i:i + EMBED_BATCH_SIZE]
        db.add_documents(documents=batch_docs, ids=batch_ids)

    print(f"Saved {len(all_docs)} embeddings -> {vector_db_dir}")
