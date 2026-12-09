"""One-command incremental data refresh.

    python -m pipeline.run refresh            # incremental (what the scheduler runs)
    python -m pipeline.run refresh --full     # refetch every professor's reviews

Steps:
  1. fetch the professor list (cheap; always in full)
  2. fetch reviews ONLY for professors that are new, whose rating count changed, or not re-checked
     in `refresh_max_age_days` (checkpointed: an interrupted run resumes)
  3. if nothing changed, stop: the live data is already current
  4. otherwise rebuild artifacts and sync the vector store in data/.staging (re-embedding only the
     chunks whose content changed), sanity-check the result, then swap it in. The live data/ is
     never half-written: the previous version is kept in data/.previous for rollback.
  5. write data/manifest.json (when, what changed); the API must be restarted to load new data
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager

from pipeline.common import Paths, atomic_write_json, log, read_json


class RefreshAborted(RuntimeError):
    pass


@contextmanager
def refresh_lock(paths: Paths):
    paths.data_root.mkdir(parents=True, exist_ok=True)
    with open(paths.data_root / ".refresh.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RefreshAborted("another refresh is already running")
        yield


def _digest(professors, reviews) -> str:
    """Order-insensitive fingerprint of the scraped data (RMP doesn't list professors in a stable order)."""
    profs = sorted(professors or [], key=lambda p: p["id"])
    return hashlib.sha1(json.dumps([profs, reviews], sort_keys=True).encode()).hexdigest()


def seed_state(professors_before: list[dict] | None, reviews: dict, fetched_at: float) -> dict:
    """First run after upgrading from the old full-refetch pipeline: treat existing reviews as fetched
    at the time of the old scrape, with the rating counts that scrape saw."""
    counts = {p["id"]: p.get("numRatings") or 0 for p in professors_before or []}
    return {pid: {"num_ratings": counts.get(pid, len(rs)), "fetched_at": fetched_at}
            for pid, rs in reviews.items() if pid in counts}


def check_sanity(new: dict, old: dict | None, max_drop: float) -> None:
    """Refuse to publish a dataset that shrank suspiciously (e.g. RMP returned a partial list)."""
    if new["professors"] == 0 or new["reviews"] == 0 or new["documents"] == 0:
        raise RefreshAborted(f"refusing to publish empty data: {new}")
    if not old:
        return
    for k in ("professors", "reviews", "documents"):
        if old.get(k) and new[k] < old[k] * (1 - max_drop):
            raise RefreshAborted(f"{k} dropped from {old[k]} to {new[k]} (> {max_drop:.0%}); "
                                 "not publishing. Re-run with --force if this is real.")


def swap_in(paths: Paths, staged_artifacts, staged_vector_db) -> None:
    """Replace live artifacts/ and vector_db/ with the staged ones; keep the old ones in .previous/."""
    prev = paths.previous
    if prev.exists():
        shutil.rmtree(prev)
    prev.mkdir(parents=True)
    for live, staged in ((paths.artifacts, staged_artifacts), (paths.vector_db, staged_vector_db)):
        if live.exists():
            os.replace(live, prev / live.name)
        os.replace(staged, live)


def rollback(paths: Paths) -> None:
    prev = paths.previous
    if not prev.exists():
        raise RefreshAborted("nothing to roll back to (no data/.previous)")
    for live in (paths.artifacts, paths.vector_db):
        if (prev / live.name).exists():
            if live.exists():
                shutil.rmtree(live)
            os.replace(prev / live.name, live)
    shutil.rmtree(prev)
    log("rolled back to the previous data; restart the API to load it")


def refresh(settings: dict, *, full: bool = False, force: bool = False, refresh_courses: bool = False,
            client=None) -> dict:
    from pipeline.fetch_professors import fetch_professors
    from pipeline.fetch_reviews import fetch_reviews_incremental
    from pipeline.rmp import RMPClient

    paths = Paths.from_settings(settings)
    raw = paths.raw
    raw.mkdir(parents=True, exist_ok=True)
    client = client or RMPClient(delay=float(settings.get("rmp_request_delay", 0.2)))
    started = time.time()

    with refresh_lock(paths):
        old_manifest = read_json(paths.manifest)

        # 1. professors
        professors_before = read_json(raw / "professors.json")
        professors = fetch_professors(client, settings["school_id"])
        log(f"professors: {len(professors)} listed (was {len(professors_before or [])})")
        if professors_before and not force and len(professors) < len(professors_before) * 0.8:
            raise RefreshAborted(f"RMP listed {len(professors)} professors, down from {len(professors_before)}; "
                                 "not trusting this response. Re-run with --force if this is real.")

        # 2. reviews (incremental, checkpointed)
        reviews_path, state_path = raw / "reviews.json", raw / "fetch_state.json"
        reviews = read_json(reviews_path, {})
        state = read_json(state_path)
        if state is None:
            # existing reviews count as just checked: a changed rating count still triggers a refetch,
            # but the first run doesn't refetch (and re-embed) everything as "stale"
            state = seed_state(professors_before, reviews, time.time())
            log(f"no fetch state yet: seeded from existing data ({len(state)} professors)")

        def checkpoint(r, s):
            atomic_write_json(reviews_path, r, indent=None)
            atomic_write_json(state_path, s, indent=None)

        fetch_stats = fetch_reviews_incremental(
            professors, client, reviews, state, full=full,
            max_age_days=float(settings.get("refresh_max_age_days", 30)), checkpoint=checkpoint, log=log)
        atomic_write_json(raw / "professors.json", professors)

        # compare with what was last *published*, not with raw/ before this run: an interrupted run can
        # leave raw/ updated but never published, and that still has to be built and swapped in
        digest = _digest(professors, reviews)
        changed = digest != (old_manifest or {}).get("digest")
        courses_missing = not (raw / "courses.json").exists()
        live_missing = not (paths.artifacts / "professors.csv").exists() or not paths.vector_db.exists()
        if not (changed or force or refresh_courses or courses_missing or live_missing):
            log("no changes since the last refresh; live data left as is")
            manifest = {**(old_manifest or {}), "last_checked": started, "last_check_stats": fetch_stats,
                        "digest": digest}
            atomic_write_json(paths.manifest, manifest)
            return {"published": False, **fetch_stats}

        # 3. course catalog (rarely changes; cached)
        from pipeline.normalize_courses import load_courses
        index = load_courses(raw, refresh=refresh_courses)

        # 4. build in staging
        from pipeline.embed import build_documents, sync_vector_store
        from pipeline.ingest import build_all
        from pipeline.normalize_courses import normalize_all_reviews

        staging = paths.staging
        if staging.exists():
            shutil.rmtree(staging)
        s_art, s_vdb = staging / paths.artifacts.name, staging / paths.vector_db.name
        s_art.mkdir(parents=True)
        if paths.vector_db.exists():
            shutil.copytree(paths.vector_db, s_vdb)  # start from the live store; only deltas get embedded

        normalize_all_reviews(reviews, index, s_art)
        build_all(raw, s_art)
        docs = build_documents(s_art)
        embed_stats = sync_vector_store(docs, s_vdb)

        counts = {"professors": len(professors), "reviews": sum(map(len, reviews.values())), "documents": len(docs)}
        if not force:
            check_sanity(counts, (old_manifest or {}).get("counts"), float(settings.get("refresh_max_drop", 0.2)))

        swap_in(paths, s_art, s_vdb)
        shutil.rmtree(staging, ignore_errors=True)

        manifest = {"published_at": started, "last_checked": started, "duration_s": round(time.time() - started),
                    "counts": counts, "fetch": fetch_stats, "embed": embed_stats, "full": full, "digest": digest}
        atomic_write_json(paths.manifest, manifest)
        log(f"published: {counts}; embeddings {embed_stats}. Restart the API to serve the new data.")
        return {"published": True, **manifest}
