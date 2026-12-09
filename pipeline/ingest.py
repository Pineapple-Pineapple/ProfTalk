import json
import pathlib
import pandas as pd

from pipeline.common import atomic_write_text


def build_professors_df(raw_dir: pathlib.Path, artifacts_dir: pathlib.Path) -> pd.DataFrame:
    profs = json.loads((raw_dir / "professors.json").read_text())

    normalized_path = artifacts_dir / "reviews_enriched.json"
    if normalized_path.exists():
        reviews = json.loads(normalized_path.read_text())
        get_course = lambda r: r.get("course_code") or r.get("class", "")
    else:
        reviews = json.loads((raw_dir / "reviews.json").read_text())
        get_course = lambda r: r.get("class", "")

    base = pd.DataFrame(profs).rename(columns={
        "id": "prof_id",
        "firstName": "first_name",
        "lastName": "last_name",
        "avgRating": "rmp_avg_rating",
        "avgDifficulty": "rmp_avg_difficulty",
        "wouldTakeAgainPercent": "rmp_pct_would_take_again",
        "numRatings": "rmp_num_ratings",
    })
    base["rmp_pct_would_take_again"] = base["rmp_pct_would_take_again"].replace(-1, pd.NA)

    rows = []
    for prof_id in base["prof_id"]:
        prof_reviews = reviews.get(prof_id, [])
        if not prof_reviews:
            rows.append({"prof_id": prof_id})
            continue

        rdf = pd.DataFrame(prof_reviews)
        total_thumbs = rdf["thumbsUpTotal"] + rdf["thumbsDownTotal"]
        thumbs_up_ratio = (
            rdf["thumbsUpTotal"].where(total_thumbs > 0) / total_thumbs.where(total_thumbs > 0)
        ).mean()

        rows.append({
            "prof_id": prof_id,
            "review_count": len(rdf),
            "avg_clarity": rdf["clarityRating"].mean(),
            "avg_helpfulness": rdf["helpfulRating"].mean(),
            "avg_difficulty": rdf["difficultyRating"].mean(),
            "avg_thumbs_up": rdf["thumbsUpTotal"].mean(),
            "avg_thumbs_down": rdf["thumbsDownTotal"].mean(),
            "thumbs_up_ratio": thumbs_up_ratio,
            "pct_mandatory_attendance": (rdf["attendanceMandatory"] == "mandatory").mean(),
            "num_unique_courses": len({get_course(r) for r in prof_reviews if get_course(r)}),
        })

    computed = pd.DataFrame(rows)
    df = base.merge(computed, on="prof_id", how="left")

    out = artifacts_dir / "professors.csv"
    atomic_write_text(out, df.to_csv(index=False))
    print(f"Saved professors ({len(df)} rows, {len(df.columns)} cols) -> {out}")
    return df


def build_reviews_df(artifacts_dir: pathlib.Path) -> pd.DataFrame:
    path = artifacts_dir / "reviews_enriched.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run 'normalize' first.")

    normalized = json.loads(path.read_text())
    rows = []
    for prof_id, prof_reviews in normalized.items():
        for r in prof_reviews:
            rows.append({
                "review_id": r["review_id"],
                "prof_id": prof_id,
                "course_code": r.get("course_code"),
                "date": r.get("date"),
                "comment": r.get("comment"),
                "clarity_rating": r.get("clarityRating"),
                "helpfulness_rating": r.get("helpfulRating"),
                "difficulty_rating": r.get("difficultyRating"),
                "would_take_again": r.get("wouldTakeAgain"),
                "grade": r.get("grade"),
                "attendance_mandatory": r.get("attendanceMandatory"),
                "rating_tags": r.get("ratingTags"),
                "thumbs_up_total": r.get("thumbsUpTotal"),
                "thumbs_down_total": r.get("thumbsDownTotal"),
            })

    df = pd.DataFrame(rows)
    out = artifacts_dir / "reviews.csv"
    atomic_write_text(out, df.to_csv(index=False))
    print(f"Saved reviews ({len(df)} rows, {len(df.columns)} cols) -> {out}")
    return df


def build_courses_df(raw_dir: pathlib.Path, artifacts_dir: pathlib.Path) -> pd.DataFrame:
    details_path = raw_dir / "courses.json"
    if not details_path.exists():
        raise FileNotFoundError(f"{details_path} not found — run 'normalize' first.")

    details = json.loads(details_path.read_text())

    courses_with_reviews: set[str] = set()
    normalized_path = artifacts_dir / "reviews_enriched.json"
    if normalized_path.exists():
        normalized = json.loads(normalized_path.read_text())
        for prof_reviews in normalized.values():
            for r in prof_reviews:
                if r.get("course_code"):
                    courses_with_reviews.add(r["course_code"])

    rows = []
    for code, d in details.items():
        rows.append({
            "course_code": code,
            "title": d.get("title"),
            "units": d.get("units"),
            "description": d.get("description"),
            "prerequisites": "; ".join(d.get("prerequisites", [])) or None,
            "prerequisites_dead": "; ".join(d.get("prerequisites_dead", [])) or None,
            "antirequisites": "; ".join(d.get("antirequisites", [])) or None,
            "antirequisites_dead": "; ".join(d.get("antirequisites_dead", [])) or None,
            "has_reviews": code in courses_with_reviews,
        })

    df = pd.DataFrame(rows)
    out = artifacts_dir / "courses.csv"
    atomic_write_text(out, df.to_csv(index=False))
    print(f"Saved courses ({len(df)} rows, {len(df.columns)} cols) -> {out}")
    return df


def build_all(raw_dir: pathlib.Path, artifacts_dir: pathlib.Path):
    build_professors_df(raw_dir, artifacts_dir)
    build_reviews_df(artifacts_dir)
    build_courses_df(raw_dir, artifacts_dir)
