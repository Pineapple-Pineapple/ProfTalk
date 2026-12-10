import pathlib

import pytest
import requests
import yaml

pytestmark = pytest.mark.smoke

BASE = "http://localhost:8000/api/query"
VALID_KINDS = {"semantic", "ranking", "lookup", "disambig", "comparison", "stats", "off_topic", "error"}


def _queries():
    cases = yaml.safe_load(pathlib.Path("tests/fixtures/intent_labels.yaml").read_text())
    return [c["query"] for c in cases]


@pytest.mark.parametrize("query", _queries())
def test_endpoint_responds_with_valid_shape(query):
    resp = requests.post(BASE, json={"query": query}, timeout=30)
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("kind") in VALID_KINDS
    if data["kind"] == "disambig":
        assert data.get("disambig_options")
    else:
        assert isinstance(data.get("answer"), str) and data["answer"]
