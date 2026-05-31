"""Build (query, expected_doc_id) pairs from the tail of long documents.

The embedder (all-mpnet-base-v2) truncates at 384 word-pieces (~1200 chars of this
corpus's content). Review text past that offset is never embedded, so a query built
from the tail should fail to retrieve its own document while truncation is in effect,
and succeed once documents fit the embedding budget.
"""
import random

# Char offset past which content is reliably in the truncated tail for this corpus.
DEFAULT_MIN_OFFSET = 1200
# Only sample documents long enough to actually have a tail.
DEFAULT_MIN_DOC_CHARS = 2500


def tail_review_line(page_content: str, min_char_offset: int) -> str | None:
    """Return a quoted review line located at/after min_char_offset, else None."""
    for line in page_content.split("\n"):
        if line.startswith('"') and len(line) > 30:
            if page_content.index(line) >= min_char_offset:
                return line
    return None


def build_tail_pairs(chroma, sample_size: int, seed: int = 0,
                     min_offset: int = DEFAULT_MIN_OFFSET,
                     min_doc_chars: int = DEFAULT_MIN_DOC_CHARS) -> list[tuple[str, str]]:
    """Return [(query_text, expected_doc_id), ...] sampled deterministically."""
    got = chroma._collection.get(include=["documents"])
    candidates = [
        (doc_id, doc)
        for doc_id, doc in zip(got["ids"], got["documents"])
        if len(doc) >= min_doc_chars
    ]
    candidates.sort(key=lambda x: x[0])  # stable order before seeding
    rng = random.Random(seed)
    rng.shuffle(candidates)

    pairs: list[tuple[str, str]] = []
    for doc_id, doc in candidates:
        line = tail_review_line(doc, min_offset)
        if line:
            pairs.append((line.strip('"'), doc_id))
        if len(pairs) >= sample_size:
            break
    return pairs


def retrieve_ids(chroma, query: str, k: int) -> list[str]:
    """Top-k document ids for a query (no metadata filter)."""
    docs = chroma.similarity_search(query, k=k)
    return [d.metadata.get("doc_id") for d in docs]
