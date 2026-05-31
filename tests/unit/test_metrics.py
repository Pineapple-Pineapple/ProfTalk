import pytest

from tests.eval.metrics import recall_at_k, mrr, accuracy


def test_recall_at_k_counts_hits():
    # 3 queries; target present in 2 of the top-k lists
    results = [
        (["a", "b"], "a"),     # hit
        (["c", "d"], "z"),     # miss
        (["e", "f"], "f"),     # hit
    ]
    assert recall_at_k(results) == pytest.approx(2 / 3)


def test_mrr_uses_reciprocal_rank():
    results = [
        (["a", "b", "c"], "a"),  # rank 1 -> 1.0
        (["x", "y", "z"], "z"),  # rank 3 -> 1/3
        (["p", "q"], "none"),    # miss -> 0
    ]
    assert mrr(results) == pytest.approx((1.0 + 1 / 3 + 0.0) / 3)


def test_accuracy():
    assert accuracy([True, True, False, True]) == pytest.approx(0.75)


def test_empty_inputs_are_zero():
    assert recall_at_k([]) == 0.0
    assert mrr([]) == 0.0
    assert accuracy([]) == 0.0
