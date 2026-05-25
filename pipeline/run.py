import argparse
import json
import pathlib
import sys
import yaml

from pipeline.fetch_professors import fetch_professors
from pipeline.fetch_reviews import fetch_reviews
from pipeline.ingest import build_dataframe

_SETTINGS_PATH = pathlib.Path("settings.yaml")

try:
    with _SETTINGS_PATH.open() as _f:
        _settings = yaml.safe_load(_f) or {}
except FileNotFoundError:
    sys.exit(f"Error: {_SETTINGS_PATH} not found. Create it before running the pipeline.")

try:
    OUTPUT_DIR = pathlib.Path(_settings["output_dir"])
    ARTIFACTS_DIR = pathlib.Path(_settings["artifacts_dir"])
    SCHOOL_ID = _settings["school_id"]
except KeyError as e:
    sys.exit(f"Error: missing required key {e} in {_SETTINGS_PATH}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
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


def main():
    parser = argparse.ArgumentParser(prog="pipeline.run")
    parser.add_argument("command", choices=["scrape", "fetch", "ingest", "all"])
    args = parser.parse_args()

    if args.command == "scrape":
        cmd_scrape()
    elif args.command == "fetch":
        cmd_fetch()
    elif args.command == "ingest":
        build_dataframe(OUTPUT_DIR, ARTIFACTS_DIR)
    elif args.command == "all":
        cmd_scrape()
        cmd_fetch()
        build_dataframe(OUTPUT_DIR, ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
