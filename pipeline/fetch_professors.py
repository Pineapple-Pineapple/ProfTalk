"""Fetch the school's professor list (one cheap paginated query; always fetched in full)."""

from __future__ import annotations

from pipeline.rmp import RMPClient

QUERY = """
query NewSearchTeachersQuery($query: TeacherSearchQuery!, $count: Int!, $cursor: String) {
    newSearch {
        teachers(query: $query, first: $count, after: $cursor) {
            edges {
                node {
                    id
                    firstName
                    lastName
                    department
                    avgRating
                    avgDifficulty
                    numRatings
                    wouldTakeAgainPercent
                }
            }
            pageInfo { hasNextPage endCursor }
        }
    }
}
"""


def fetch_professors(client: RMPClient, school_id: str, max_passes: int = 3) -> list[dict]:
    """RMP's pagination isn't stable: a pass can return some professors twice and skip others. Duplicates
    are the tell, so keep re-listing (merging by id) until a pass comes back clean."""
    merged: dict[str, dict] = {}
    for _ in range(max_passes):
        nodes = list(client.paginate(
            QUERY, {"query": {"schoolID": school_id, "text": ""}},
            connection=lambda data: data["newSearch"]["teachers"], page_size=1000,
        ))
        ids = [n["id"] for n in nodes]
        merged.update({n["id"]: n for n in nodes})
        if len(ids) == len(set(ids)):
            break
    return sorted(merged.values(), key=lambda p: p["id"])
