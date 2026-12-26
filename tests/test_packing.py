"""Packed execution preserves pair identity even across split and mixed-size batches."""

import pytest

from ranklens_lab.routing import execute


@pytest.mark.parametrize("size", [1, 2, 3, 9])
def test_interleaved_and_shared_documents(size):
    corpus = {"a": "x", "b": "data " * 5, "c": "skip", "d": "several words"}
    texts = {"q": "a", "r": "long question", "s": "unscored"}
    base = [dict(id=q, ranking=list("abdc"), latency_ms=2) for q in texts]
    plan = {"q": 3, "r": 2, "s": 0}
    calls = []

    def scorer(pairs):
        calls.append(pairs)
        return [len(d) if q == "a" else -len(d) for q, d in pairs]

    packed = execute(corpus, texts, base, scorer, plan, pack_size=size)
    assert all(0 < len(call) <= size for call in calls)
    assert sum(map(len, calls)) == 5
    assert all(d != "skip" and q != "unscored" for call in calls for q, d in call)
    assert all("latency_ms" not in r and "rerank_ms" not in r for r in packed)
    scalar = execute(corpus, texts, base, scorer, plan)
    assert [r["ranking"] for r in packed] == [r["ranking"] for r in scalar]
    assert [r["scored_pairs"] for r in packed] == [3, 2, 0]


def test_packed_invalid_scores_and_zero_budget():
    args = ({"a": "1", "b": "2"}, {"q": "q"}, [dict(id="q", ranking=["a", "b"])])
    for size in (0, -1, 1.2, True):
        with pytest.raises(ValueError):
            execute(*args, lambda pairs: [], {"q": 0}, pack_size=size)
    for scores in ([0], [float("nan"), 1], [1, 2, 3]):
        with pytest.raises(ValueError):
            execute(*args, lambda pairs, values=scores: values, {"q": 2}, pack_size=2)
    assert (
        execute(*args, lambda pairs: pytest.fail(), {"q": 0}, pack_size=3)[0]["scored_pairs"] == 0
    )
