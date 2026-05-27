import argparse
import json
import pathlib
import sys
import yaml

from pipeline.embed import build_vector_store
from pipeline.fetch_professors import fetch_professors
from pipeline.fetch_reviews import fetch_reviews
from pipeline.ingest import build_all
from pipeline.normalize_courses import (
    scrape_canonical_courses,
    fetch_course_details,
    build_index,
    normalize_all_reviews,
)

_SETTINGS_PATH = pathlib.Path("settings.yaml")

try:
    with _SETTINGS_PATH.open() as _f:
        _settings = yaml.safe_load(_f) or {}
except FileNotFoundError:
    sys.exit(f"Error: {_SETTINGS_PATH} not found. Create it before running the pipeline.")

try:
    OUTPUT_DIR = pathlib.Path(_settings["output_dir"])
    ARTIFACTS_DIR = pathlib.Path(_settings["artifacts_dir"])
    VECTOR_DB_DIR = pathlib.Path(_settings["vector_db_dir"])
    SCHOOL_ID = _settings["school_id"]
except KeyError as e:
    sys.exit(f"Error: missing required key {e} in {_SETTINGS_PATH}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
RMP_URL = "https://www.ratemyprofessors.com/graphql"
RMP_HEADERS = {
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 6.1; WOW64; rv:40.0) Gecko/20100101 Firefox/40.0"
}


def cmd_scrape():
    fetch_professors(SCHOOL_ID, RMP_URL, RMP_HEADERS, OUTPUT_DIR)


def cmd_fetch():
    profs_path = OUTPUT_DIR / "professors.json"
    try:
        professors = json.loads(profs_path.read_text())
    except FileNotFoundError:
        sys.exit(f"Error: {profs_path} not found. Run 'scrape' first.")
    except json.JSONDecodeError as e:
        sys.exit(f"Error: {profs_path} is not valid JSON: {e}")
    fetch_reviews(professors, RMP_URL, RMP_HEADERS, OUTPUT_DIR)


def cmd_normalize():
    reviews_path = OUTPUT_DIR / "reviews.json"
    try:
        reviews = json.loads(reviews_path.read_text())
    except FileNotFoundError:
        sys.exit(f"Error: {reviews_path} not found. Run 'fetch' first.")

    details_path = OUTPUT_DIR / "courses.json"
    if details_path.exists():
        details = json.loads(details_path.read_text())
        courses = sorted(details.keys())
        print(f"Using cached course details ({len(courses)} courses)")
    else:
        courses, course_meta = scrape_canonical_courses(OUTPUT_DIR)
        canonical_set = set(courses)
        details = fetch_course_details(course_meta, canonical_set, OUTPUT_DIR)

    dead_courses: list[str] = sorted({
        code
        for d in details.values()
        for field in ("prerequisites_dead", "antirequisites_dead")
        for code in d.get(field, [])
    })
    print(f"Found {len(dead_courses)} dead course codes for index")

    index = build_index(courses, dead_courses)
    normalize_all_reviews(reviews, index, ARTIFACTS_DIR)


def main():
    parser = argparse.ArgumentParser(prog="pipeline.run")
    parser.add_argument("command", choices=["scrape", "fetch", "normalize", "ingest", "embed", "all"])
    args = parser.parse_args()

    if args.command == "scrape":
        cmd_scrape()
    elif args.command == "fetch":
        cmd_fetch()
    elif args.command == "normalize":
        cmd_normalize()
    elif args.command == "ingest":
        build_all(OUTPUT_DIR, ARTIFACTS_DIR)
    elif args.command == "embed":
        build_vector_store(ARTIFACTS_DIR, VECTOR_DB_DIR)
    elif args.command == "all":
        cmd_scrape()
        cmd_fetch()
        cmd_normalize()
        build_all(OUTPUT_DIR, ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
