import json
import requests
from tqdm import tqdm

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


def fetch_professors(school_id, url, headers, output_dir):
    professors = []
    cursor = None

    with tqdm(desc="Scraping professors", unit="prof") as pbar:
        while True:
            variables = {"query": {"schoolID": school_id, "text": ""}, "count": 1000}
            if cursor:
                variables["cursor"] = cursor

            resp = requests.post(url, json={"query": QUERY, "variables": variables}, headers=headers)
            resp.raise_for_status()

            body = resp.json()
            if errors := body.get("errors"):
                raise RuntimeError(f"GraphQL errors: {errors}")
            page = body["data"]["newSearch"]["teachers"]

            batch = [edge["node"] for edge in page["edges"]]
            professors.extend(batch)
            pbar.update(len(batch))

            if not page["pageInfo"]["hasNextPage"]:
                break
            cursor = page["pageInfo"]["endCursor"]

    out = output_dir / "professors.json"
    out.write_text(json.dumps(professors, indent=2))
    print(f"Saved {len(professors)} professors -> {out}")
    return professors
