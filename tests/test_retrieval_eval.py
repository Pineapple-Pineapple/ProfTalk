import json
import pathlib

import pytest
import yaml

from tests.eval.metrics import recall_at_k, mrr
from tests.eval.corpus import build_tail_pairs, retrieve_ids

pytestmark = pytest.mark.retrieval

BASELINES = json.loads(pathlib.Path("tests/baselines.json").read_text())
AUTO_SAMPLE_SIZE = 100
AUTO_K = 8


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


def test_auto_tail_recall_and_mrr(chroma):
    pairs = build_tail_pairs(chroma, sample_size=AUTO_SAMPLE_SIZE, seed=0)
    assert len(pairs) >= 50, "not enough long docs sampled — check corpus"
    results = [(retrieve_ids(chroma, q, AUTO_K), expected) for q, expected in pairs]
    r = recall_at_k(results)
    m = mrr(results)
    print(f"\nauto tail recall@{AUTO_K}: {r:.3f} (baseline {BASELINES['retrieval']['auto_recall']})")
    print(f"auto tail MRR: {m:.3f} (baseline {BASELINES['retrieval']['auto_mrr']})")
    assert r >= BASELINES["retrieval"]["auto_recall"]
    assert m >= BASELINES["retrieval"]["auto_mrr"]
