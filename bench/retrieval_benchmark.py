"""Retrieval benchmark: dense (current) vs. BM25 vs. hybrid vs. hybrid + cross-encoder rerank.

Three query sets, all scored on the same 18,976-chunk Chroma store with no metadata filter:

  golden     the hand-written queries in tests/fixtures/golden_retrieval.yaml (realistic, small)
  templated  300 professor questions generated from templates for 300 randomly sampled professors
             (larger, but synthetic: phrasing is less varied than real students')
  findability  150 review sentences already in the store -> their professor (tests exact-text retrieval;
             keyword search wins this by construction, so it is reported but not used to pick a winner)

A query is a hit at k if a chunk for the expected professor (or course) is in the top k.

    python -m bench.retrieval_benchmark
"""

from __future__ import annotations

import json
import pathlib
import random
import time

import pandas as pd
import yaml
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from api.hybrid import HybridStore, rrf_fuse
from tests.eval.corpus import sample_review_pairs

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "results"
SETTINGS = yaml.safe_load((ROOT / "settings.yaml").read_text())
KS = (1, 5, 20)
DEPTH = 30  # candidates per retriever (= retrieval_k in settings.yaml); the reranker sees this many

TEMPLATES = [
    "is {last} a good prof",
    "what do students say about {first} {last}",
    "is professor {last} a hard marker",
    "how is {last} for {dept}",
    "{first} {last} reviews",
    "would you recommend taking a class with {last}",
]


def golden_set() -> list[dict]:
    cases = yaml.safe_load((ROOT / "tests/fixtures/golden_retrieval.yaml").read_text())
    out = []
    for c in cases:
        if "expect_course" in c:
            out.append({"query": c["query"], "field": "course_code", "expect": [c["expect_course"]]})
        else:
            out.append({"query": c["query"], "field": "name", "expect": c["expect_profs"]})
    return out


def templated_set(store: HybridStore, n: int = 300, seed: int = 0) -> list[dict]:
    profs = pd.read_csv(ROOT / "data/artifacts/professors.csv")
    in_store = {m.get("prof_id") for m in store._metas}
    profs = profs[profs.prof_id.isin(in_store) & (profs.rmp_num_ratings >= 5)]
    rows = profs.sample(n=min(n, len(profs)), random_state=seed).to_dict("records")
    rng = random.Random(seed)
    out = []
    for i, r in enumerate(rows):
        q = TEMPLATES[i % len(TEMPLATES)].format(first=r["first_name"], last=r["last_name"],
                                                 dept=str(r["department"]).lower())
        out.append({"query": q, "field": "prof_id", "expect": [r["prof_id"]]})
    rng.shuffle(out)
    return out


def handwritten_sets() -> dict[str, list[dict]]:
    """bench/queries_handwritten.yaml, split by query kind and by how many ratings the professor has."""
    cases = yaml.safe_load((ROOT / "bench/queries_handwritten.yaml").read_text())
    conv = lambda cs: [{"query": c["query"], "field": "prof_id", "expect": c["expect"]} for c in cs]
    out = {f"handwritten_{k}": conv([c for c in cases if c["kind"] == k]) for k in ("named", "paraphrase")}
    for t in ("many", "medium", "few"):
        out[f"handwritten_tier_{t}"] = conv([c for c in cases if c["tier"] == t])
    return out


def findability_set(store: HybridStore, n: int = 150) -> list[dict]:
    pairs = sample_review_pairs(store._dense, sample_size=n, seed=0)
    return [{"query": q, "field": "prof_id", "expect": [pid]} for q, pid in pairs]


def evaluate(name: str, retrieve, cases: list[dict], store: HybridStore) -> dict:
    hits = {k: 0 for k in KS}
    rr, t0 = 0.0, time.time()
    for c in cases:
        ids = retrieve(c["query"])[: max(KS)]
        vals = [store._metas[store._index[i]].get(c["field"]) for i in ids]
        ranks = [r for r, v in enumerate(vals) if v in c["expect"]]
        first = ranks[0] if ranks else None
        for k in KS:
            hits[k] += first is not None and first < k
        rr += 1 / (first + 1) if first is not None else 0
    n = len(cases)
    return {"retriever": name, "n": n, **{f"recall@{k}": round(hits[k] / n, 4) for k in KS},
            "mrr@20": round(rr / n, 4), "ms_per_query": round(1000 * (time.time() - t0) / n, 1)}


def main():
    emb = HuggingFaceEmbeddings(model_name=SETTINGS["embedding_model"],
                                encode_kwargs={"normalize_embeddings": True})  # same as api/query.py
    dense = Chroma(persist_directory=str(ROOT / SETTINGS["vector_db_dir"]), embedding_function=emb)
    store = HybridStore(dense, fetch_k=DEPTH)
    reranker = CrossEncoder(SETTINGS["reranker_model"])
    print(f"{len(store._ids)} chunks indexed", flush=True)

    def rerank(query, ids):
        if not ids:
            return ids
        scores = reranker.predict([(query, store._texts[store._index[i]]) for i in ids])
        return [i for _, i in sorted(zip(scores, ids), key=lambda p: -p[0])]

    dense_ids = lambda q: store.dense_search_ids(q, DEPTH)
    bm25_ids = lambda q: store.bm25_search_ids(q, DEPTH)
    hybrid_ids = lambda q: rrf_fuse([dense_ids(q), bm25_ids(q)], DEPTH)
    retrievers = {
        "Dense (current)": dense_ids,
        "Dense + rerank (current pipeline)": lambda q: rerank(q, dense_ids(q)),
        "BM25 keyword": bm25_ids,
        "Hybrid (dense + BM25, RRF)": hybrid_ids,
        "Hybrid + rerank": lambda q: rerank(q, hybrid_ids(q)),
    }
    import sys
    sets = {"golden": golden_set(), "templated": templated_set(store), "findability": findability_set(store),
            **handwritten_sets()}
    only = sys.argv[1:]  # optional: names of sets to run (default: all)
    if only:
        sets = {k: v for k, v in sets.items() if k in only}
    results = []
    for set_name, cases in sets.items():
        for name, fn in retrievers.items():
            r = {"set": set_name, **evaluate(name, fn, cases, store)}
            results.append(r)
            print(r, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "retrieval.json"
    if only and path.exists():  # merge: keep results for sets not rerun
        results = [r for r in json.loads(path.read_text()) if r["set"] not in sets] + results
    path.write_text(json.dumps(results, indent=1))
    df = pd.DataFrame(results)
    (OUT / "retrieval.md").write_text(df.to_markdown(index=False))


if __name__ == "__main__":
    main()
