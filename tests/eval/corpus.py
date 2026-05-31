"""Sample review text embedded in the store and check it retrieves the right professor.

After the chunking fix every review the store holds is embedded in full (no 384-token
truncation), so a query built from a review line should retrieve a chunk carrying that
review's professor. This metric guards that property — it drops if embeddings start
silently truncating again, or if retrieval regresses.
"""
import random


def review_lines_from_doc(page_content: str) -> list[str]:
    """The quoted student-review lines in a document (pure; unit-tested)."""
    return [ln for ln in page_content.split("\n") if ln.startswith('"') and len(ln) > 40]


def sample_review_pairs(chroma, sample_size: int, seed: int = 0) -> list[tuple[str, str]]:
    """Deterministically sample (review_text, prof_id) from review lines in the store."""
    got = chroma._collection.get(include=["documents", "metadatas"])
    pool: list[tuple[str, str]] = []
    for doc, meta in zip(got["documents"], got["metadatas"]):
        pid = meta.get("prof_id")
        if not pid:
            continue
        for line in review_lines_from_doc(doc):
            pool.append((line.strip('"')[:600], str(pid)))
    pool.sort()  # stable order before seeding
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:sample_size]


def retrieve_prof_ids(chroma, query: str, k: int) -> list[str]:
    """prof_ids of the top-k documents for a query (no metadata filter)."""
    docs = chroma.similarity_search(query, k=k)
    return [str(d.metadata.get("prof_id")) for d in docs]
