"""Retrieval / classification metrics. A 'result' is (retrieved_ids, expected_id)."""


def recall_at_k(results: list[tuple[list, object]]) -> float:
    """Fraction of queries whose expected id appears anywhere in its retrieved list."""
    if not results:
        return 0.0
    hits = sum(1 for retrieved, expected in results if expected in retrieved)
    return hits / len(results)


def mrr(results: list[tuple[list, object]]) -> float:
    """Mean reciprocal rank; 0 contribution when the expected id is absent."""
    if not results:
        return 0.0
    total = 0.0
    for retrieved, expected in results:
        if expected in retrieved:
            total += 1.0 / (retrieved.index(expected) + 1)
    return total / len(results)


def accuracy(flags: list[bool]) -> float:
    if not flags:
        return 0.0
    return sum(bool(f) for f in flags) / len(flags)
