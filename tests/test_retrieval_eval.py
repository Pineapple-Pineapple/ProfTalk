import json
import pathlib

import pytest
import yaml

from tests.eval.metrics import recall_at_k, mrr
from tests.eval.corpus import sample_review_pairs, retrieve_prof_ids

pytestmark = pytest.mark.retrieval

BASELINES = json.loads(pathlib.Path("tests/baselines.json").read_text())
REVIEW_SAMPLE_SIZE = 150
REVIEW_K = 8


def _golden_cases():
    return yaml.safe_load(pathlib.Path("tests/fixtures/golden_retrieval.yaml").read_text())


def test_golden_recall(chroma):
    results = []
    for case in _golden_cases():
        docs = chroma.similarity_search(case["query"], k=case["k"])
        if "expect_course" in case:
            found = {d.metadata.get("course_code") for d in docs}
            results.append(([*found], case["expect_course"]))
        else:
            found = {d.metadata.get("name") for d in docs}
            # a case may list several acceptable profs; it's a hit if ANY appears
            expected = case["expect_profs"][0]
            hit = any(e in found for e in case["expect_profs"])
            results.append(([expected] if hit else [], expected))
    score = recall_at_k(results)
    print(f"\ngolden recall@k: {score:.3f} (baseline {BASELINES['retrieval']['golden_recall']})")
    assert score >= BASELINES["retrieval"]["golden_recall"]


def test_review_findability(chroma):
    """A review embedded in the store should retrieve a chunk for its own professor.
    Sharply sensitive to embedding truncation: it was ~0.46 before the chunking fix
    (most review text never reached the embedder) and jumps once every chunk fits."""
    pairs = sample_review_pairs(chroma, sample_size=REVIEW_SAMPLE_SIZE, seed=0)
    assert len(pairs) >= 100, "not enough review lines sampled — check the store"
    results = [(retrieve_prof_ids(chroma, q, REVIEW_K), pid) for q, pid in pairs]
    r = recall_at_k(results)
    m = mrr(results)
    print(f"\nreview->prof recall@{REVIEW_K}: {r:.3f} (baseline {BASELINES['retrieval']['review_recall']})")
    print(f"review->prof MRR: {m:.3f} (baseline {BASELINES['retrieval']['review_mrr']})")
    assert r >= BASELINES["retrieval"]["review_recall"]
    assert m >= BASELINES["retrieval"]["review_mrr"]


def test_chunks_fit_embedding_budget(chroma, settings):
    """The core of the chunking fix: stored docs must fit the embedder's 384-token
    window so nothing is silently dropped before the vector is computed. Pre-fix, 66%
    of docs blew this budget; post-fix essentially none should."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(settings["embedding_model"])
    docs = chroma._collection.get(include=["documents"])["documents"]
    sample = docs[:: max(1, len(docs) // 800)]  # ~800 evenly-spaced docs
    over = sum(len(tok.encode(d, add_special_tokens=False)) > 384 for d in sample)
    frac = over / len(sample)
    print(f"\ndocs over 384 tokens: {over}/{len(sample)} ({frac:.1%})")
    assert frac <= 0.02
