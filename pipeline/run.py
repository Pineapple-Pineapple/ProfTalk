"""Data pipeline CLI.

    python -m pipeline.run refresh [--full] [--force] [--refresh-courses]   incremental update (use this)
    python -m pipeline.run status                                            what's live and how fresh
    python -m pipeline.run rollback                                          restore the previous data

Individual steps (for debugging; `all` runs them in order, in place, and re-embeds everything):
    scrape | fetch | normalize | ingest | embed [--full] | all
"""

import argparse
import datetime
import json
import sys

from pipeline.common import Paths, load_settings, log, read_json
from pipeline.normalize_courses import load_courses

_settings = load_settings()
PATHS = Paths.from_settings(_settings)
if "school_id" not in _settings:
    sys.exit("Error: missing required key 'school_id' in settings.yaml")


def _client():
    from pipeline.rmp import RMPClient
    return RMPClient(delay=float(_settings.get("rmp_request_delay", 0.2)))


def cmd_scrape():
    from pipeline.common import atomic_write_json
    from pipeline.fetch_professors import fetch_professors
    PATHS.raw.mkdir(parents=True, exist_ok=True)
    profs = fetch_professors(_client(), _settings["school_id"])
    atomic_write_json(PATHS.raw / "professors.json", profs)
    log(f"Saved {len(profs)} professors -> {PATHS.raw / 'professors.json'}")


def cmd_fetch(full: bool = True):
    from pipeline.common import atomic_write_json
    from pipeline.fetch_reviews import fetch_reviews_incremental
    professors = read_json(PATHS.raw / "professors.json")
    if professors is None:
        sys.exit(f"Error: {PATHS.raw / 'professors.json'} not found. Run 'scrape' first.")
    reviews = read_json(PATHS.raw / "reviews.json", {}) if not full else {}
    state = read_json(PATHS.raw / "fetch_state.json", {}) if not full else {}

    def checkpoint(r, s):
        atomic_write_json(PATHS.raw / "reviews.json", r, indent=None)
        atomic_write_json(PATHS.raw / "fetch_state.json", s, indent=None)

    fetch_reviews_incremental(professors, _client(), reviews, state, full=full,
                              max_age_days=float(_settings.get("refresh_max_age_days", 30)),
                              checkpoint=checkpoint, log=log)


def cmd_normalize():
    from pipeline.normalize_courses import normalize_all_reviews
    reviews = read_json(PATHS.raw / "reviews.json")
    if reviews is None:
        sys.exit(f"Error: {PATHS.raw / 'reviews.json'} not found. Run 'fetch' first.")
    PATHS.artifacts.mkdir(parents=True, exist_ok=True)
    normalize_all_reviews(reviews, load_courses(PATHS.raw), PATHS.artifacts)


def cmd_ingest():
    from pipeline.ingest import build_all
    build_all(PATHS.raw, PATHS.artifacts)


def cmd_embed(full: bool = False):
    from pipeline.embed import build_vector_store
    build_vector_store(PATHS.artifacts, PATHS.vector_db, full=full)


def cmd_status():
    m = read_json(PATHS.manifest)
    if not m:
        print("No manifest yet: data was built by hand or never refreshed. Run 'refresh'.")
        return
    fmt = lambda t: datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M") if t else "never"
    print(f"published:    {fmt(m.get('published_at'))}  ({m.get('counts')})")
    print(f"last checked: {fmt(m.get('last_checked'))}")
    for k in ("fetch", "embed", "last_check_stats"):
        if m.get(k):
            print(f"{k}: {m[k]}")


def main():
    parser = argparse.ArgumentParser(prog="pipeline.run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["refresh", "status", "rollback",
                                            "scrape", "fetch", "normalize", "ingest", "embed", "all"])
    parser.add_argument("--full", action="store_true",
                        help="refresh/embed: refetch every professor / re-embed every document")
    parser.add_argument("--force", action="store_true", help="refresh: publish even if sanity checks fail")
    parser.add_argument("--refresh-courses", action="store_true", help="re-scrape the course catalog")
    args = parser.parse_args()

    if args.command == "refresh":
        from pipeline.refresh import RefreshAborted, refresh
        try:
            refresh(_settings, full=args.full, force=args.force, refresh_courses=args.refresh_courses)
        except RefreshAborted as e:
            log(f"refresh aborted: {e}")
            sys.exit(2)
    elif args.command == "status":
        cmd_status()
    elif args.command == "rollback":
        from pipeline.refresh import rollback
        rollback(PATHS)
    elif args.command == "scrape":
        cmd_scrape()
    elif args.command == "fetch":
        cmd_fetch(full=True)
    elif args.command == "normalize":
        cmd_normalize()
    elif args.command == "ingest":
        cmd_ingest()
    elif args.command == "embed":
        cmd_embed(full=args.full)
    elif args.command == "all":
        cmd_scrape()
        cmd_fetch(full=True)
        cmd_normalize()
        cmd_ingest()
        cmd_embed(full=True)


if __name__ == "__main__":
    main()
