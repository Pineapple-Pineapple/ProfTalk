import json
import requests
from tqdm import tqdm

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


def fetch_reviews(professors, url, headers, output_dir):
    reviews = {}

    for prof in tqdm(professors, desc="Fetching reviews", unit="prof"):
        prof_id = prof["id"]
        name = f"{prof.get('firstName', '')} {prof.get('lastName', '')}".strip()
        prof_reviews = []
        cursor = None

        while True:
            variables = {"id": prof_id, "count": 20}
            if cursor:
                variables["cursor"] = cursor

            resp = requests.post(url, json={"query": QUERY, "variables": variables}, headers=headers)
            resp.raise_for_status()

            body = resp.json()
            if errors := body.get("errors"):
                tqdm.write(f"Warning: skipping {name}: {errors[0]['message']}")
                break

            node = body["data"].get("node")
            if node is None:
                break

            page = node["ratings"]
            for edge in page["edges"]:
                prof_reviews.append(edge["node"])

            if not page["pageInfo"]["hasNextPage"]:
                break
            cursor = page["pageInfo"]["endCursor"]

        if prof_reviews:
            reviews[prof_id] = prof_reviews

    out = output_dir / "reviews.json"
    out.write_text(json.dumps(reviews, indent=2))
    total = sum(len(v) for v in reviews.values())
    print(f"Saved {total} reviews for {len(reviews)} professors -> {out}")
    return reviews
