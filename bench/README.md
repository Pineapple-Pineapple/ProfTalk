# Retrieval benchmark: why ProfTalk now uses hybrid search

ProfTalk used to find reviews with **embedding (dense) search only**: each review chunk and each question
become vectors, and the closest vectors win. That captures meaning well ("harsh grader" ≈ "tough marker"),
but embeddings are known to be weak on **rare exact strings**, and most student questions contain one: a
professor's surname, a course code. This benchmark measures how much that matters and what fixes it.

![Retrieval results](results/retrieval.png)

## Result

| Query set | Metric | Before (dense + reranker) | **After (hybrid + reranker)** |
|---|---|---|---|
| 38 hand-written questions (`tests/fixtures/golden_retrieval.yaml`) | right prof in top 20 | 97% | **100%** |
| 300 generated professor questions | right prof ranked #1 | 61% | **87%** |
| 300 generated professor questions | right prof in top 20 | 65% | **99%** |
| 150 review quotes (exact text) | right prof in top 20 | 45% | **99%** |
| 24 new student-style questions with a name | right prof ranked #1 | 15/24 | **20/24** |
| 24 new questions with **no name**, paraphrased from reviews | right prof in top 20 | 9/24 | **16/24** |
| 18 new questions about profs with only **2-6 ratings** | right prof in top 20 | 7/18 | **17/18** |

**The old pipeline couldn't find the professor at all (not even in the top 20) for 35% of simple
questions** like "is professor Kahl a hard marker". Adding BM25 keyword search and fusing the two ranked
lists with Reciprocal Rank Fusion fixes almost all of them: 99% in the top 20. The cost is 1.2 s to build the
keyword index at startup and well under 1 ms per query.

Full numbers (recall@1/5/20, MRR, latency, all 5 retrievers): [results/retrieval.md](results/retrieval.md).

### Why hybrid and not keyword-only?

Keyword search alone scores about the same as hybrid on the name-heavy sets. The new name-free paraphrase
set was meant to show where the semantic half pays off, and the evidence there is **weaker than I expected**:

| No-name paraphrases (24) | ranked #1 | in top 20 |
|---|---|---|
| Embeddings + reranker (before) | 4 | 9 |
| Keyword search only | 8 | 15 |
| **Hybrid + reranker (after)** | **10** | **16** |

Even without names, embeddings alone did worst. Students reuse the distinctive words of the reviews they
paraphrase ("textbook", "cheat sheet", "laptops"), and with ~19k chunks, many generic chunks sit close in
embedding space. Against keyword-only, hybrid + reranker is mixed. In the top 20 it ties or is within one
query on every set. At rank 1 it wins on the new named, paraphrase, few-ratings and medium sets, but loses
on four: original (92% vs 95%), generated (87% vs 91%), review quotes (75% vs 77%) and 60+ rating profs
(9/18 vs 11/18). Every one of these gaps is a few queries. The honest summary: **adding keywords is what
fixed retrieval; whether also keeping embeddings helps is not settled by this data.** I kept hybrid
because it does better on the realistic hand-written questions, where the gaps are also too small
to be conclusive.

### Professors with few ratings are where embeddings fail most

For professors with 2-6 ratings, the old pipeline found the right one in the top 20 for only 7 of 18
questions; hybrid finds 17. For professors with 60+ ratings, it's 12/18 vs 14/18. A rarely reviewed
professor has only one or two chunks, so an embedding search that misses them has no second chance, and
their names are the rarest tokens, which is exactly what BM25 rewards.

## Method

- **Same store, no filters:** all retrievers search the same 18,976 review chunks in `data/vector_db`, with no
  metadata filter, so the comparison isolates the ranking method.
- **Retrievers:** dense (`all-mpnet-base-v2`, configured exactly as in `api/query.py`), BM25 (Okapi,
  k1=1.2, b=0.75, implemented in NumPy in `api/hybrid.py`), hybrid (RRF with k=60 over the top 30 of each),
  and each of those + the existing `ms-marco-MiniLM-L-6-v2` cross-encoder reranker over the top 30.
- **Query sets:**
  - *golden*: the existing hand-written set (realistic, but small: one miss = 2.6 points)
  - *templated*: 300 professors sampled at random (seed 0, ≥5 ratings), one question each from 6 templates
    such as "is professor {last} a hard marker" or "how is {last} for {department}"
  - *handwritten* (`bench/queries_handwritten.yaml`): 48 queries I wrote after reading the actual reviews
    of 24 randomly sampled professors (seed 42): 9 with 60+ ratings, 6 with 15-40, 9 with 2-6. Each
    professor gets one **named** query written the way students type ("dworkin bio 2c03 how bad is it",
    misspellings like "kursat sozer") and one **paraphrase** with no name: a distinctive detail from their
    reviews, reworded rather than quoted ("first year engineering prof who bans laptops and ipads in
    lecture"). Course subjects mentioned in paraphrases were checked against the course catalog.
  - *findability*: 150 review sentences already in the store (the existing `test_review_findability` test).
    Keyword search wins this by construction, so it shows the dense model's blind spot rather than picking
    the winner.
- A query is a hit at k if any chunk for the expected professor (or course) is in the top k.

## Limitations

- The hand-written sets are small (24 per kind, 12-18 per rating tier): one query is 4-8 points. Read them
  as counts, not precise rates. I wrote them after reading the reviews, which can leak review wording
  into the query even when paraphrasing.
- Some paraphrases plausibly fit more than one professor ("chem prof who talks fast but is hilarious");
  only the professor the detail came from counts as a hit, so the paraphrase numbers are a lower bound.
- The templated questions are less varied than real ones.
- Retrieval quality only. The final answer is written by Claude Haiku and isn't scored here.

## Reproduce

```bash
pip install -r requirements-dev.txt
python -m bench.retrieval_benchmark   # ~10 min on CPU; writes bench/results/retrieval.{json,md}
python -m bench.retrieval_benchmark handwritten_paraphrase   # rerun only some sets (merges into the results)
python bench/plot.py                  # writes bench/results/retrieval.png
pytest tests/unit/test_hybrid.py      # BM25 formula, filters, RRF, drop-in behavior
```

Set `retrieval_mode: dense` in `settings.yaml` to switch the app back to embedding-only search.
