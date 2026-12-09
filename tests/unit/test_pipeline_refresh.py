"""Unit coverage for the incremental refresh pipeline: HTTP retries, change detection,
stable review ids, the incremental vector-store sync, and the staged swap / rollback."""
import pytest
import requests
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from pipeline.common import Paths
from pipeline.fetch_reviews import fetch_reviews_incremental, plan_review_fetch
from pipeline.normalize_courses import stable_review_ids
from pipeline.refresh import RefreshAborted, check_sanity, rollback, seed_state, swap_in
from pipeline.rmp import RMPClient, RMPError, RMPGraphQLError

DAY = 86400


# --- RMP client ---

class FakeResp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, json, headers, timeout):
        self.calls.append(json)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(responses, **kw):
    sleeps = []
    c = RMPClient(delay=0, session=FakeSession(responses), sleep=sleeps.append, **kw)
    return c, sleeps


def test_client_retries_transient_failures_then_succeeds():
    c, sleeps = client([requests.ConnectionError(), FakeResp(503), FakeResp(200, {"data": {"ok": 1}})])
    assert c.post("q", {}) == {"ok": 1}
    assert c.requests_made == 3 and len(sleeps) == 2


def test_client_honors_retry_after():
    c, sleeps = client([FakeResp(429, headers={"Retry-After": "7"}), FakeResp(200, {"data": {}})])
    c.post("q", {})
    assert 7.0 in sleeps


def test_client_gives_up_after_retries():
    c, _ = client([FakeResp(502)] * 3, retries=2)
    with pytest.raises(RMPError):
        c.post("q", {})


def test_client_does_not_retry_graphql_errors():
    c, _ = client([FakeResp(200, {"errors": [{"message": "bad id"}]})])
    with pytest.raises(RMPGraphQLError):
        c.post("q", {})
    assert c.requests_made == 1


def test_paginate_follows_cursor():
    page = lambda nodes, more, cur: FakeResp(200, {"data": {"c": {
        "edges": [{"node": n} for n in nodes], "pageInfo": {"hasNextPage": more, "endCursor": cur}}}})
    c, _ = client([page([1, 2], True, "x"), page([3], False, None)])
    assert list(c.paginate("q", {}, lambda d: d["c"], page_size=2)) == [1, 2, 3]
    assert c.session.calls[1]["variables"]["cursor"] == "x"


def test_fetch_professors_repairs_unstable_pagination(monkeypatch):
    from pipeline import fetch_professors as fp
    passes = iter([[{"id": "a"}, {"id": "a"}, {"id": "b"}],   # shifted order: "a" twice, "c" skipped
                   [{"id": "c"}, {"id": "b"}, {"id": "a"}]])
    c = RMPClient(delay=0)
    monkeypatch.setattr(c, "paginate", lambda *a, **k: next(passes))
    assert [p["id"] for p in fp.fetch_professors(c, "school")] == ["a", "b", "c"]


# --- change detection ---

PROFS = [{"id": "a", "numRatings": 5}, {"id": "b", "numRatings": 3}, {"id": "c", "numRatings": 0},
         {"id": "d", "numRatings": 2}, {"id": "e", "numRatings": 4}]


def test_plan_fetches_only_new_changed_and_stale():
    now = 100 * DAY
    state = {"a": {"num_ratings": 5, "fetched_at": now - DAY},        # unchanged, fresh -> skip
             "b": {"num_ratings": 2, "fetched_at": now - DAY},        # count changed
             "e": {"num_ratings": 4, "fetched_at": now - 40 * DAY}}   # stale
    todo, why = plan_review_fetch(PROFS, state, {"a", "b", "e"}, full=False, max_age_days=30, now=now)
    assert sorted(todo) == ["b", "d", "e"]          # c has no ratings; d is new
    assert why == {"new": 1, "count_changed": 1, "stale": 1, "full": 0}


def test_plan_does_not_refetch_prof_whose_reviews_came_back_empty():
    # RMP can report ratings but return no reviews; once fetched, that's recorded in state, not reviews
    state = {"d": {"num_ratings": 2, "fetched_at": 0}}
    todo, _ = plan_review_fetch([{"id": "d", "numRatings": 2}], state, set(), full=False, max_age_days=30, now=1)
    assert todo == []


def test_change_digest_ignores_professor_order():
    from pipeline.refresh import _digest
    a, b = {"id": "a", "numRatings": 1}, {"id": "b", "numRatings": 2}
    assert _digest([a, b], {"a": []}) == _digest([b, a], {"a": []})
    assert _digest([a, b], {"a": []}) != _digest([a, {**b, "numRatings": 3}], {"a": []})


def test_plan_full_fetches_everyone_with_ratings():
    todo, why = plan_review_fetch(PROFS, {}, set(), full=True, max_age_days=30, now=0)
    assert sorted(todo) == ["a", "b", "d", "e"] and why["full"] == 4


def test_incremental_fetch_updates_and_drops_delisted(monkeypatch):
    import pipeline.fetch_reviews as fr
    monkeypatch.setattr(fr, "fetch_one", lambda client, pid: [{"comment": f"new {pid}"}])
    reviews = {"a": [{"comment": "old a"}], "gone": [{"comment": "x"}]}
    state = {"a": {"num_ratings": 5, "fetched_at": 0}, "gone": {"num_ratings": 1, "fetched_at": 0}}
    saves = []
    stats = fetch_reviews_incremental([{"id": "a", "numRatings": 6}], RMPClient(delay=0), reviews, state,
                                      now=10, checkpoint=lambda r, s: saves.append(1), log=lambda m: None)
    assert reviews == {"a": [{"comment": "new a"}]} and "gone" not in state
    assert state["a"] == {"num_ratings": 6, "fetched_at": 10}
    assert stats["fetched"] == 1 and saves


def test_seed_state_uses_previous_scrape_counts():
    s = seed_state([{"id": "a", "numRatings": 9}], {"a": [{}] * 8, "zombie": [{}]}, fetched_at=5)
    assert s == {"a": {"num_ratings": 9, "fetched_at": 5}}


# --- stable review ids ---

def test_review_ids_are_stable_and_unique():
    rs = [{"date": "2024", "class": "X", "comment": "great"}, {"date": "2024", "class": "X", "comment": "great"},
          {"date": "2023", "class": "Y", "comment": "meh"}]
    ids = stable_review_ids("p1", rs)
    assert ids == stable_review_ids("p1", rs)           # same on every run
    assert len(set(ids)) == 3                           # exact duplicates still get distinct ids
    assert stable_review_ids("p2", rs)[2] != ids[2]     # scoped to the professor


# --- vector store sync ---

def _doc(i, text):
    return Document(page_content=text, metadata={"doc_id": i, "prof_id": "p"})


def test_sync_reembeds_only_changes(tmp_path):
    from pipeline.embed import sync_vector_store
    emb = DeterministicFakeEmbedding(size=16)
    s1 = sync_vector_store([_doc("a", "one"), _doc("b", "two")], tmp_path, embeddings=emb)
    assert s1["added"] == 2
    s2 = sync_vector_store([_doc("a", "one"), _doc("b", "TWO"), _doc("c", "three")], tmp_path, embeddings=emb)
    assert (s2["unchanged"], s2["updated"], s2["added"], s2["deleted"]) == (1, 1, 1, 0)
    s3 = sync_vector_store([_doc("a", "one")], tmp_path, embeddings=emb)
    assert (s3["unchanged"], s3["deleted"]) == (1, 2)

    from langchain_chroma import Chroma
    db = Chroma(persist_directory=str(tmp_path), embedding_function=emb)
    assert db.get()["ids"] == ["a"]


def test_sync_backfills_hashes_on_legacy_store_without_reembedding(tmp_path):
    from langchain_chroma import Chroma
    from pipeline.embed import sync_vector_store
    emb = DeterministicFakeEmbedding(size=16)
    Chroma(persist_directory=str(tmp_path), embedding_function=emb).add_documents(
        [_doc("a", "one"), _doc("b", "two")], ids=["a", "b"])  # no content_hash, like old builds
    s = sync_vector_store([_doc("a", "one"), _doc("b", "changed")], tmp_path, embeddings=emb)
    assert (s["unchanged"], s["updated"], s["hash_backfilled"]) == (1, 1, 1)
    assert sync_vector_store([_doc("a", "one"), _doc("b", "changed")], tmp_path, embeddings=emb)["unchanged"] == 2


# --- publish safety ---

def test_sanity_rejects_empty_or_shrunk_data():
    ok = {"professors": 100, "reviews": 1000, "documents": 500}
    check_sanity(ok, {"professors": 100, "reviews": 1100, "documents": 500}, max_drop=0.2)
    with pytest.raises(RefreshAborted):
        check_sanity({**ok, "reviews": 0}, None, max_drop=0.2)
    with pytest.raises(RefreshAborted):
        check_sanity({**ok, "documents": 300}, {"documents": 500}, max_drop=0.2)


def test_swap_in_and_rollback(tmp_path):
    paths = Paths(tmp_path / "raw", tmp_path / "artifacts", tmp_path / "vector_db")
    for d, tag in ((paths.artifacts, "old"), (paths.vector_db, "old"),
                   (paths.staging / "artifacts", "new"), (paths.staging / "vector_db", "new")):
        d.mkdir(parents=True)
        (d / "f").write_text(tag)
    swap_in(paths, paths.staging / "artifacts", paths.staging / "vector_db")
    assert (paths.artifacts / "f").read_text() == "new" and (paths.vector_db / "f").read_text() == "new"
    assert (paths.previous / "artifacts" / "f").read_text() == "old"
    rollback(paths)
    assert (paths.artifacts / "f").read_text() == "old" and not paths.previous.exists()


def _refresh_env(tmp_path, monkeypatch, profs, reviews):
    """refresh() with RMP calls stubbed out; building stops at the course step with a sentinel."""
    import json
    import pipeline.fetch_professors as fp
    import pipeline.fetch_reviews as fr
    import pipeline.normalize_courses as nc
    from pipeline import refresh as rf
    raw = tmp_path / "raw"; raw.mkdir()
    (raw / "professors.json").write_text(json.dumps(profs))
    (raw / "reviews.json").write_text(json.dumps(reviews))
    (raw / "courses.json").write_text("{}")
    art = tmp_path / "artifacts"; art.mkdir(); (art / "professors.csv").write_text("x")
    (tmp_path / "vector_db").mkdir()
    monkeypatch.setattr(fp, "fetch_professors", lambda client, school: profs)
    monkeypatch.setattr(fr, "fetch_reviews_incremental", lambda *a, **k: {"fetched": 0})

    class Build(Exception):
        pass

    def stop(*a, **k):
        raise Build
    monkeypatch.setattr(nc, "load_courses", stop)
    settings = {"output_dir": str(raw), "artifacts_dir": str(art), "vector_db_dir": str(tmp_path / "vector_db"),
                "school_id": "s"}
    return rf, settings, Build, tmp_path / "manifest.json"


def test_refresh_skips_when_published_digest_matches(tmp_path, monkeypatch):
    import json
    profs, reviews = [{"id": "a", "numRatings": 1}], {"a": [{"comment": "x"}]}
    rf, settings, Build, manifest = _refresh_env(tmp_path, monkeypatch, profs, reviews)
    manifest.write_text(json.dumps({"digest": rf._digest(profs, reviews), "published_at": 1}))
    assert rf.refresh(settings, client=object())["published"] is False


def test_refresh_rebuilds_raw_left_unpublished_by_an_interrupted_run(tmp_path, monkeypatch):
    # raw/ already holds the new reviews (fetched by a run that died before publishing): nothing new is
    # fetched this time, but the published digest differs, so it must still build
    import json
    profs, reviews = [{"id": "a", "numRatings": 2}], {"a": [{"comment": "x"}, {"comment": "new"}]}
    rf, settings, Build, manifest = _refresh_env(tmp_path, monkeypatch, profs, reviews)
    manifest.write_text(json.dumps({"digest": "published-before-the-crash", "published_at": 1}))
    with pytest.raises(Build):
        rf.refresh(settings, client=object())
    manifest.unlink()  # no manifest at all (data published by the old manual pipeline): also builds
    with pytest.raises(Build):
        rf.refresh(settings, client=object())
