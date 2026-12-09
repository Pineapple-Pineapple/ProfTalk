"""Fetch reviews incrementally: only professors whose rating count changed, who are new, or whose
reviews haven't been re-checked in `max_age_days` (reviews can be edited or removed without the
count changing). Progress is checkpointed, so an interrupted run resumes where it stopped.

State file (raw/fetch_state.json): {prof_id: {"num_ratings": int, "fetched_at": unix seconds}}
"""

from __future__ import annotations

import time
from typing import Callable

from pipeline.rmp import RMPClient, RMPGraphQLError

QUERY = """
query RatingsListQuery($id: ID!, $count: Int!, $cursor: String) {
    node(id: $id) {
        ... on Teacher {
            ratings(first: $count, after: $cursor) {
                edges {
                    node {
                        date
                        comment
                        class
                        clarityRating
                        helpfulRating
                        difficultyRating
                        wouldTakeAgain
                        grade
                        attendanceMandatory
                        ratingTags
                        thumbsUpTotal
                        thumbsDownTotal
                    }
                }
                pageInfo { hasNextPage endCursor }
            }
        }
    }
}
"""


def plan_review_fetch(professors: list[dict], state: dict, have_reviews: set[str], *, full: bool,
                      max_age_days: float, now: float) -> tuple[list[str], dict[str, int]]:
    """Which professors need their reviews (re)fetched, and why. Pure function (unit-tested)."""
    todo, reasons = [], {"new": 0, "count_changed": 0, "stale": 0, "full": 0}
    for p in professors:
        pid, n = p["id"], p.get("numRatings") or 0
        if n == 0:
            continue  # nothing to fetch
        s = state.get(pid)
        if full:
            why = "full"
        elif s is None:
            why = "new"  # (a prof can have ratings but no visible reviews: state, not reviews, says "seen")
        elif s.get("num_ratings") != n:
            why = "count_changed"
        elif now - s.get("fetched_at", 0) > max_age_days * 86400:
            why = "stale"
        else:
            continue
        todo.append(pid)
        reasons[why] += 1
    return todo, reasons


def fetch_one(client: RMPClient, prof_id: str) -> list[dict]:
    return list(client.paginate(QUERY, {"id": prof_id},
                                connection=lambda data: (data.get("node") or {}).get("ratings"), page_size=20))


def fetch_reviews_incremental(professors: list[dict], client: RMPClient, reviews: dict, state: dict, *,
                              full: bool = False, max_age_days: float = 30, now: float | None = None,
                              checkpoint: Callable[[dict, dict], None] | None = None,
                              checkpoint_every: int = 100, log: Callable[[str], None] = print) -> dict:
    """Update `reviews` and `state` in place. Returns stats. Professors no longer listed are dropped."""
    now = now if now is not None else time.time()
    listed = {p["id"] for p in professors}
    for pid in [pid for pid in reviews if pid not in listed]:
        reviews.pop(pid)
        state.pop(pid, None)

    todo, reasons = plan_review_fetch(professors, state, set(reviews), full=full, max_age_days=max_age_days,
                                      now=now)
    by_id = {p["id"]: p for p in professors}
    log(f"reviews: {len(todo)} of {len(professors)} professors to fetch {reasons}")
    stats = {"planned": len(todo), **reasons, "fetched": 0, "failed": 0, "reviews_before": sum(map(len, reviews.values()))}
    for i, pid in enumerate(todo, 1):
        try:
            got = fetch_one(client, pid)
        except RMPGraphQLError as e:
            stats["failed"] += 1
            log(f"  skipping {pid}: {e}")
            continue
        if got:
            reviews[pid] = got
        else:
            reviews.pop(pid, None)
        state[pid] = {"num_ratings": by_id[pid].get("numRatings") or 0, "fetched_at": now}
        stats["fetched"] += 1
        if checkpoint and i % checkpoint_every == 0:
            checkpoint(reviews, state)
            log(f"  {i}/{len(todo)} professors fetched ({client.requests_made} requests so far)")
    if checkpoint:
        checkpoint(reviews, state)
    stats["reviews_after"] = sum(map(len, reviews.values()))
    stats["requests"] = client.requests_made
    return stats
