import numpy as np
import pytest

from api.hybrid import BM25Index, HybridStore, matches, rrf_fuse, tokenize


def test_tokenize_keeps_course_codes_and_names():
    assert tokenize("Is Sekerinski good for 2LC3? (COMPSCI)") == ["is", "sekerinski", "good", "for", "2lc3",
                                                                   "compsci"]


def test_bm25_prefers_rare_matching_term():
    docs = ["the prof is good", "the prof is good and kind", "sekerinski is a prof", "nothing here"]
    s = BM25Index(docs).scores("sekerinski prof")
    assert int(np.argmax(s)) == 2
    assert s[3] == 0


def test_bm25_matches_reference_formula():
    docs = ["a b b", "b c", "a"]
    idx = BM25Index(docs, k1=1.2, b=0.75)
    # hand-computed for query "b" on doc 0: tf=2, len=3, avgdl=2, n=3, df=2
    idf = np.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    expected = idf * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / 2))
    assert idx.scores("b")[0] == pytest.approx(expected, rel=1e-5)


def test_filter_matching_covers_shapes_used_by_the_api():
    m = {"aspect": "course", "course_code": "COMPSCI 2LC3", "name": "Wolfram Kahl"}
    assert matches(m, None)
    assert matches(m, {"aspect": "course"})
    assert matches(m, {"aspect": {"$eq": "course"}})
    assert matches(m, {"$and": [{"aspect": {"$eq": "course"}}, {"course_code": {"$eq": "COMPSCI 2LC3"}}]})
    assert not matches(m, {"$and": [{"aspect": {"$eq": "teaching"}}, {"name": {"$eq": "Wolfram Kahl"}}]})
    assert matches(m, {"$or": [{"aspect": "teaching"}, {"name": {"$in": ["Wolfram Kahl"]}}]})


def test_rrf_rewards_agreement():
    fused = rrf_fuse([["a", "b", "c"], ["d", "b", "e"]], k=5)
    assert fused[0] == "b"  # ranked 2nd by both beats 1st by only one
    assert set(fused) == {"a", "b", "c", "d", "e"}


class _FakeCollection:
    def __init__(self, ids, docs, metas):
        self.ids, self.docs, self.metas = ids, docs, metas

    def get(self, include=None, **kw):
        return {"ids": self.ids, "documents": self.docs, "metadatas": self.metas}


class _FakeDense:
    """Stands in for langchain Chroma: returns docs in a fixed order, honoring the filter."""

    def __init__(self, ids, docs, metas):
        self._collection = _FakeCollection(ids, docs, metas)

    def similarity_search(self, query, k=4, filter=None):
        from langchain_core.documents import Document
        out = [Document(page_content=d, metadata=m) for d, m in zip(self._collection.docs, self._collection.metas)
               if matches(m, filter)]
        return out[:k]


def test_hybrid_store_is_a_drop_in_and_respects_filters():
    ids = ["d0", "d1", "d2"]
    docs = ["kind prof teaching", "harsh grader sekerinski", "course on logic"]
    metas = [{"doc_id": i, "aspect": a} for i, a in zip(ids, ["teaching", "teaching", "course"])]
    store = HybridStore(_FakeDense(ids, docs, metas), fetch_k=3)
    top = store.similarity_search("sekerinski", k=1)
    assert top[0].metadata["doc_id"] == "d1"  # keyword hit wins even though dense ranks it 2nd
    only_course = store.similarity_search("sekerinski", k=3, filter={"aspect": "course"})
    assert [d.metadata["doc_id"] for d in only_course] == ["d2"]
    assert store._collection is store._dense._collection  # attribute forwarding
