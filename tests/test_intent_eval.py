import json
import pathlib

import pytest
import yaml

from tests.eval.metrics import accuracy

pytestmark = pytest.mark.intent

BASELINES = json.loads(pathlib.Path("tests/baselines.json").read_text())


def _cases():
    return yaml.safe_load(pathlib.Path("tests/fixtures/intent_labels.yaml").read_text())


@pytest.fixture(scope="module")
def extract_intent():
    # Importing api.query constructs the Anthropic client; only happens under --run-intent.
    from api.query import _extract_intent
    return _extract_intent


def test_intent_classification(extract_intent):
    cases = _cases()
    predictions = [(_c, extract_intent(_c["query"])) for _c in cases]

    kind_flags = [pred.get("kind") == case["kind"] for case, pred in predictions]
    target_flags = [
        pred.get("target") == case["target"]
        for case, pred in predictions if "target" in case
    ]

    kind_acc = accuracy(kind_flags)
    target_acc = accuracy(target_flags)

    print(f"\nkind accuracy:   {kind_acc:.3f} (baseline {BASELINES['intent']['kind_accuracy']})")
    print(f"target accuracy: {target_acc:.3f} (baseline {BASELINES['intent']['target_accuracy']})")
    print("\n--- misclassified kinds ---")
    for case, pred in predictions:
        if pred.get("kind") != case["kind"]:
            print(f"  {case['query']!r}: expected {case['kind']}, got {pred.get('kind')}")
    print("\n--- reported (non-gated) fields, first 5 ---")
    for case, pred in predictions[:5]:
        print(f"  {case['query']!r}: course_code={pred.get('course_code')} "
              f"rank_by={pred.get('rank_by')} rank_direction={pred.get('rank_direction')}")

    assert kind_acc >= BASELINES["intent"]["kind_accuracy"]
    assert target_acc >= BASELINES["intent"]["target_accuracy"]
