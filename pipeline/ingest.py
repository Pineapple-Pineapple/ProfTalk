import json
import pathlib
import pandas as pd


def build_dataframe(raw_dir: pathlib.Path, artifacts_dir: pathlib.Path) -> pd.DataFrame:
    profs = json.loads((raw_dir / "professors.json").read_text())
    reviews: dict = json.loads((raw_dir / "reviews.json").read_text())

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
            "num_unique_courses": rdf["class"].nunique(),
        })

    computed = pd.DataFrame(rows)
    df = base.merge(computed, on="prof_id", how="left")

    out = artifacts_dir / "professors.csv"
    df.to_csv(out, index=False)
    print(f"Saved DataFrame ({len(df)} professors, {len(df.columns)} columns) -> {out}")
    return df
