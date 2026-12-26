import pytest

from ranklens_lab.budget import sweep


def test_replay_respects_tail_and_cost():
    queries = [dict(id="q", query="query", qrels={"b": 1})]
    baseline = [dict(id="q", ranking=list("abc"), scores=[5, 4, 3])]
    scored = [dict(id="q", ranking=list("cba"), scores=[0.9, 0.8, 0.7])]
    table = sweep(queries, baseline, scored, depths=(2, 3), margins=(None, 1))
    assert [t["scored_pairs"] for t in table] == [2, 0, 3, 0]
    assert [t["hit1"] for t in table] == [1, 0, 0, 0]
    with pytest.raises(ValueError, match="every candidate"):
        sweep(queries, baseline, [dict(scored[0], scored_pairs=2)])
    with pytest.raises(ValueError, match="pools"):
        sweep(queries, baseline, [dict(id="q", ranking=["c"])])


def test_replay_scored_tie_respects_baseline_order():
    q = [dict(id="q", query="query", qrels={"b": 1})]
    run = [dict(id="q", ranking=list("ba"), scores=[1, 1])]
    assert sweep(q, run, run)[0]["hit1"] == 1
