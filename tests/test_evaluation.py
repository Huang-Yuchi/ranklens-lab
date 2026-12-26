import math

import pytest

from ranklens_lab import apply_reviews, compare, gate, mine, read_jsonl
from ranklens_lab.data import validate_runs
from ranklens_lab.metrics import score

Q = [
    {"id": "q1", "query": "cache", "qrels": {"a": 3, "b": 1, "c": 0}},
    {"id": "q2", "query": "layer", "qrels": {"b": 1}},
    {"id": "q3", "query": "none", "qrels": {}},
]
A = [
    {"id": "q1", "ranking": ["a", "b"]},
    {"id": "q2", "ranking": []},
    {"id": "q3", "ranking": ["c"]},
]
B = [
    {"id": "q2", "ranking": ["b"]},
    {"id": "q1", "ranking": ["d", "b"]},
    {"id": "q3", "ranking": []},
]
DOCS = {"a": "A", "b": "B", "c": "C", "d": "D"}


def test_paired_by_key_and_no_answer():
    out = compare(Q, A, B, corpus=DOCS, hints={"q1": {"d"}})
    assert out["counts"] == {
        "gained": 1,
        "lost": 1,
        "stable_hit": 0,
        "unanswerable": 1,
        "missed": 0,
    }
    assert out["delta"]["hit"] == 0
    assert out["delta"]["false_return_rate"] == -1
    assert out["candidate"]["hit"] == 0.5
    assert out["candidate"]["recall"] == 0.5
    assert out["baseline"]["recall"] == 0.25
    assert out["ci95"]["hit"] == [-1, 1]
    assert out["rows"][0]["tags"] == [
        "below_cutoff",
        "pool_changed",
        "unjudged_top",
        "possible_missing_label",
    ]
    assert compare(Q, A, B)["delta"] == out["delta"]
    assert compare(Q, A, B, k=2)["counts"]["stable_hit"] == 1


def test_ndcg_mrr():
    result = score(Q[0]["qrels"], ["c", "b", "a"], 3)
    assert result["hit"] == result["recall"] == 1
    assert result["mrr"] == 0.5
    assert result["ndcg"] == pytest.approx((1 / math.log2(3) + 7 / 2) / (7 + 1 / math.log2(3)))
    assert score({"b": 1}, ["b"], 5)["precision"] == 0.2


def test_failure_conditions_and_missing_latency():
    out = compare(Q, A, B)
    assert len(gate(out, max_lost=0, min_delta={"hit": 0.1}, max_p95_ms=50)) == 3
    assert gate(out, max_lost=1, min_delta={"hit": 0}) == []
    with pytest.raises(ValueError):
        gate(out, max_lost=math.nan)
    timed = [dict(r, latency_ms=i) for i, r in enumerate(A)]
    result = compare(Q, A, timed)
    assert result["candidate"]["p50_ms"] == 1
    assert gate(result, max_p95_ms=2) == []
    assert gate(compare(Q[2:], A[2:], B[2:]), max_lost=0)


def test_no_shared_state_and_deterministic():
    qs = [dict(id="q", query="text", qrels={"a": 3})]
    base = [dict(id="q", ranking=["a"])]
    out = compare(qs, base, base)
    assert out == compare(qs, base, base)
    base[0]["ranking"].clear()
    qs[0]["qrels"].clear()
    assert out["rows"][0]["baseline"] == ["a"]
    assert out["rows"][0]["qrels"] == {"a": 3}


@pytest.mark.parametrize(
    "bad",
    [
        {"ranking": ["a", "a"]},
        {"ranking": [2]},
        {"ranking": [""]},
        {"ranking": None},
        {"scores": []},
        {"scores": [False]},
        {"scores": [1, 2], "ranking": ["a", "b"]},
        {"latency_ms": -1},
        {"latency_ms": float("inf")},
        {"scored_pairs": 2.5},
    ],
)
def test_run_validation(bad):
    with pytest.raises(ValueError):
        validate_runs([{"id": "q", "ranking": ["a"], **bad}])


def test_validate_set():
    with pytest.raises(ValueError, match="mismatch"):
        compare(Q, A[:-1], B)
    with pytest.raises(ValueError, match="duplicate"):
        compare(Q, A + A, B)
    with pytest.raises(ValueError, match="list"):
        compare(iter(Q), A, B)
    with pytest.raises(ValueError, match="unknown hint"):
        compare(Q, A, B, corpus=DOCS, hints={"q1": {"z"}})


@pytest.mark.parametrize("bad", ['{"a":1,"a":2}', '{"v":NaN}', "[]", '{"v":1e999}'])
def test_bad_jsonl(tmp_path, bad):
    f = tmp_path / "invalid.jsonl"
    f.write_text("\n" + bad, encoding="utf-8")
    with pytest.raises(ValueError, match=":2:"):
        read_jsonl(f)


def test_reviews_immutable_and_mining():
    decisions = [dict(id="q1", doc_id="d", grade=0)]
    revised = apply_reviews(Q, DOCS, decisions)
    assert "d" not in Q[0]["qrels"]
    pairs, queue = mine(Q, DOCS, B)
    assert not pairs and queue[0]["reason"] == "unjudged"
    pairs, queue = mine(revised, DOCS, B)
    assert [(p["positive"], p["negative"]) for p in pairs] == [("A", "D")]
    assert not queue
    with pytest.raises(ValueError, match="duplicate"):
        apply_reviews(Q, DOCS, decisions * 2)
    with pytest.raises(ValueError, match="conflict"):
        apply_reviews(Q, DOCS, [dict(id="q1", doc_id="a", grade=0)])


def test_hints_filter_aliases_and_weak_negatives():
    corpus = dict(DOCS, alias=" d ")
    pairs, queue = mine(Q, corpus, B, allow_unjudged=True, hints={"q1": {"alias"}})
    assert not pairs and queue[0]["reason"] == "possible_positive"
    pairs, _ = mine(Q, DOCS, B, allow_unjudged=True)
    assert pairs[0]["source"] == "weak"
