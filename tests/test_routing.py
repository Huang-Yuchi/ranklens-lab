"""Independent checks for calibration, allocation, replay and execution."""

import json
import math
import random
from copy import deepcopy
from itertools import product

import pytest

from ranklens_lab import read_jsonl, write_jsonl
from ranklens_lab.cli import main
from ranklens_lab.routing import allocate, execute, fit_router, plan, predict, replay


def _fixture():
    labels = [
        dict(id="dev1", query="prices", qrels={"b": 1}),
        dict(id="dev2", query="terms and conditions", qrels={"a": 1}),
    ]
    base = [
        dict(id="dev1", ranking=list("abc"), scores=[1, 1, 1]),
        dict(id="dev2", ranking=list("abc"), scores=[10, 4, 1]),
    ]
    scored = [dict(id=x["id"], ranking=list("bac"), scores=[5, 3, 2]) for x in base]
    return labels, base, scored


def test_closed_form_ridge_and_json_round_trip():
    labels, base, scored = _fixture()
    model = fit_router(labels, base, scored[::-1], depths=[5, 2], k=1, alpha=2)
    # With two observations every nonconstant standardized feature is +/-1.
    # X X^T has one nonzero eigenvalue, twice the number of such features.
    assert model["depths"] == [2, 5]
    assert model["n_train"] == 2
    p = len(model["features"])
    expected = 2 * p / (2 * p + 2)
    assert model == fit_router(labels[::-1], base[::-1], scored, depths=[2, 5], k=1, alpha=2)
    as_json = json.dumps(model, allow_nan=False)
    assert "prices" not in as_json and "dev1" not in as_json
    texts = {"test1": "rates", "test2": "how to start"}
    test = [dict(row, id=k) for k, row in zip(texts, base, strict=True)]
    gains = predict(json.loads(as_json), texts, test)
    assert gains["test1"] == pytest.approx({0: 0, 2: expected, 3: expected})
    assert gains["test2"] == pytest.approx({0: 0, 2: -expected, 3: -expected})
    assert plan(model, texts, test, budget=4) == {"test1": 2, "test2": 0}
    assert plan(model, texts, test, budget=0) == dict.fromkeys(texts, 0)


def test_query_overlap_checks_case_unicode_and_spacing_and_can_opt_in_for_live_traffic():
    labels, base, scored = _fixture()
    model = fit_router(labels, base, scored)
    text = {"new": " ｔERMS\t AND   CONDITIONS "}
    test = [dict(base[0], id="new")]
    with pytest.raises(ValueError, match="texts overlap"):
        plan(model, text, test, budget=3)
    assert "new" in plan(model, text, test, budget=3, allow_text_overlap=True)
    with pytest.raises(ValueError, match="IDs overlap"):
        predict(model, {"dev1": "live"}, base[:1], allow_text_overlap=True)
    with pytest.raises(ValueError, match="boolean"):
        predict(model, text, test, allow_text_overlap="false")


def test_targets_use_graded_ideal_and_keep_absent_positives():
    labels, base, scored = _fixture()
    labels[0]["qrels"] = {"a": 1, "b": 3, "c": 2}
    labels[1]["qrels"] = {"outside": 1}
    model = fit_router(labels, base, scored, k=2, depths=[2])
    discount = 1 / math.log2(3)
    expected = ((7 + discount) - (1 + 7 * discount)) / (7 + 3 * discount)
    assert model["n_train"] == 2
    assert model["heads"][0]["intercept"] == pytest.approx(expected / 2)


def test_missing_positives_and_unroutable_rows_are_excluded_but_ids_remain_blocked():
    labels, base, scored = _fixture()
    labels[1]["qrels"] = {}
    labels.append(dict(id="empty", query="empty", qrels={"outside": 1}))
    empty = dict(id="empty", ranking=[])
    model = fit_router(labels, [*base, empty], [*scored, empty])
    assert model["n_train"] == 1
    for row in (*base, empty):
        with pytest.raises(ValueError, match="overlap"):
            plan(model, {row["id"]: "new wording"}, [row], budget=2)
    labels[0]["qrels"] = {"a": 0}
    with pytest.raises(ValueError, match="positive"):
        fit_router(labels, [*base, empty], [*scored, empty])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"depths": []},
        {"depths": [0]},
        {"depths": [1, 2]},
        {"depths": [2, 2]},
        {"depths": [2.0]},
        {"alpha": float("nan")},
        {"alpha": False},
        {"alpha": -1},
        {"alpha": 0},
        {"k": 0},
        {"k": True},
    ],
)
def test_invalid_training_options(kwargs):
    with pytest.raises(ValueError):
        fit_router(*_fixture(), **kwargs)


def test_reject_incomplete_scores_pool_changes_and_bad_models():
    labels, base, scored = _fixture()
    model = fit_router(labels, base, scored)
    for first in (
        dict(scored[0], scored_pairs=2),
        dict(id="dev1", ranking=list("abc")),
        dict(scored[0], ranking=list("bad")),
        dict(scored[0], scores=[1, 2, 3]),
        dict(scored[0], scores=[math.nan, 1, 0]),
    ):
        with pytest.raises(ValueError):
            fit_router(labels, base, [first, scored[1]])
        with pytest.raises(ValueError):
            replay(base, [first, scored[1]], {"dev1": 0, "dev2": 0})
    texts = {"test": "query"}
    test = [dict(base[0], id="test")]
    for bad in (
        None,
        {},
        dict(model, heads=[]),
        dict(model, heads=[{}] * len(model["depths"])),
        dict(model, depths=model["depths"][::-1]),
        dict(model, scale=[0] * len(model["scale"])),
        dict(model, mean=[float("inf")] * len(model["mean"])),
        dict(model, fitted_ids=["unknown"]),
        dict(model, features=[]),
    ):
        with pytest.raises(ValueError):
            predict(bad, texts, test)
    with pytest.raises(ValueError, match="first-stage"):
        predict(model, texts, [dict(id="test", ranking=list("abc"))])
    with pytest.raises(ValueError, match="non-empty"):
        predict(model, {"test": ""}, test)
    with pytest.raises(ValueError, match="mismatch"):
        predict(model, {"other": "text"}, test)


def test_dp_matches_exhaustive_search_including_minimum_cost_tie_break():
    rng = random.Random(82)
    for _ in range(100):
        gains = {
            str(i): {0: 0.0, **{d: rng.randrange(-2, 7) / 8 for d in (2, 3, 5)}} for i in range(4)
        }
        cap = rng.randrange(20)
        options = list(gains.values())

        def objective(costs, options=options):
            gain = sum(g[c] for g, c in zip(options, costs, strict=True))
            return gain, -sum(costs)

        optimum = max(objective(x) for x in product(*options) if sum(x) <= cap)
        choice = allocate(gains, budget=cap)
        assert objective(list(choice.values())) == optimum
        assert choice == allocate(dict(reversed(gains.items())), budget=cap)


def test_allocation_avoids_greedy_trap_and_breaks_equal_ties_by_id():
    # Spending 3 for 0.6 ranks first per unit, but two pairs of 2 yield 0.7.
    gains = {"x": {0: 0, 3: 0.6}, "y": {0: 0, 2: 0.35}, "z": {0: 0, 2: 0.35}}
    assert allocate(gains, budget=4) == {"x": 0, "y": 2, "z": 2}
    assert allocate(gains, budget=2) == {"x": 0, "y": 2, "z": 0}
    assert allocate({"x": {0: 0, 2: 0, 5: -1}}, budget=10**12) == {"x": 0}
    with pytest.raises(ValueError, match="too large"):
        allocate({str(i): {0: 0, 2: 1} for i in range(10000)}, budget=15000)


@pytest.mark.parametrize("value", [-1, 2.5, True, "9"])
def test_bad_budget(value):
    with pytest.raises(ValueError, match="budget"):
        allocate({"q": {0: 0}}, budget=value)


@pytest.mark.parametrize(
    "values", [{}, {1: 0}, {0: 1}, {0: 0, 1: 0.5}, {0: 0, 2: math.inf}, {0: 0, "5": 0.2}]
)
def test_bad_action_table(values):
    with pytest.raises(ValueError):
        allocate({"q": values}, budget=10)


def test_short_and_empty_lists_are_free():
    model = fit_router(*_fixture())
    texts = {"zero": "empty", "one": "singleton"}
    base = [dict(id="zero", ranking=[]), dict(id="one", ranking=["x"])]
    chosen = plan(model, texts, base, budget=20)
    assert chosen == {"zero": 0, "one": 0}
    run = execute({"x": "text"}, texts, base, lambda _: pytest.fail("called"), chosen)
    assert all(r["scored_pairs"] == 0 for r in run)
    assert [r["ranking"] for r in run] == [[], ["x"]]


def test_replay_and_execution_agree_on_ties_prefix_tail_cost_and_timing():
    base = [
        dict(id=q, ranking=list("abcd"), scores=[4, 3, 2, 1], latency_ms=3)
        for q in ["skip", "full", "part"]
    ]
    original = deepcopy(base)
    scored = [dict(id=r["id"], ranking=list("dcba"), scores=[9, 7, 3, 3]) for r in base]
    texts = {r["id"]: r["id"] for r in base}
    docs = {x: x for x in "abcd"}
    chosen = {"full": 4, "part": 3, "skip": 0}
    calls = []

    def scorer(pairs):
        calls.extend(pairs)
        return [dict(a=3, b=3, c=7, d=9)[doc] for _, doc in pairs]

    live = execute(docs, texts, base, scorer, chosen)
    offline = replay(base, scored[::-1], chosen)
    assert calls == [("full", x) for x in "abcd"] + [("part", x) for x in "abc"]
    assert base == original
    assert [r["ranking"] for r in offline] == [list("abcd"), list("dcab"), list("cabd")]
    assert offline[0]["scores"] == [4, 3, 2, 1]
    assert offline[1]["scores"] == [9, 7, 3, 3]
    assert "scores" not in offline[2]
    for row, simulated in zip(live, offline, strict=True):
        assert row.pop("latency_ms") == 3 + row.pop("rerank_ms")
        assert row == simulated
    assert sum(r["scored_pairs"] for r in live) == len(calls)


def test_invalid_plan_or_corpus_rejected_before_scorer_runs():
    _, base, _ = _fixture()
    texts = {row["id"]: "query" for row in base}
    docs = {doc: doc for doc in "abc"}

    def unused(_):
        pytest.fail("should validate the batch first")

    for bad_plan in ({"dev1": 2}, *({"dev1": 2, "dev2": v} for v in (-1, 1, 4, 2.0, True))):
        with pytest.raises(ValueError):
            execute(docs, texts, base, unused, bad_plan)
    with pytest.raises(ValueError, match="document text"):
        execute({"a": "x"}, texts, base, unused, {"dev1": 2, "dev2": 2})
    for bad in ([1], [math.nan, 0], [0, 1, 2]):
        with pytest.raises(ValueError):
            execute(docs, texts, base, lambda _, result=bad: result, {"dev1": 2, "dev2": 2})


def test_cli_calibrate_on_real_linear_scores_plan_without_labels_replay_and_execute(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)

    def run(command, code=0):
        assert main(command.split()) == code

    write_jsonl(
        "pairs.jsonl",
        [dict(query="monitor", positive="monitor status", negative="account settings")],
    )
    run("train --pairs pairs.jsonl --output cpu.json")
    docs = {"A": "account settings", "B": "shipping delivery"}
    write_jsonl("corpus.jsonl", [dict(id=key, text=v) for key, v in docs.items()])
    write_jsonl("dev.jsonl", [dict(id="d", query="delivery", qrels={"B": 1})])
    write_jsonl("test.jsonl", [dict(id="t", query="shipping")])
    for split, qid in (("dev", "d"), ("test", "t")):
        write_jsonl(
            f"{split}.base", [dict(id=qid, ranking=["A", "B"], scores=[5, 4], latency_ms=1)]
        )
        run(
            f"rerank --model cpu.json --queries {split}.jsonl --corpus corpus.jsonl "
            f"--run {split}.base --output {split}.full"
        )
    fit = "fit-router --queries dev.jsonl --baseline dev.base --scored dev.full --depths 2 -k 1"
    run(fit + " --output router.json")
    route = "route --router router.json --queries test.jsonl --baseline test.base --budget 2"
    run(route + " --plan-only --output plan.jsonl")
    assert read_jsonl("plan.jsonl") == [dict(id="t", depth=2, predicted_delta=1.0)]
    capsys.readouterr()
    run(route + " --plan-only --solver bounded --output fast.jsonl")
    report = json.loads(capsys.readouterr().out.splitlines()[0])
    assert report["spent"] == report["budget"] == 2
    assert report["max_forecast_regret"] == 0
    assert report["forecast_sum"] == report["upper_bound"] == 1
    assert read_jsonl("fast.jsonl") == read_jsonl("plan.jsonl")
    token_route = (
        route.replace("--budget 2", "--budget 30") + " --token-lengths lens.jsonl --plan-only"
    )
    costs = dict(id="t", ranking=["A", "B"], lengths=[10, 20])
    write_jsonl("lens.jsonl", [costs])
    run(token_route + " --output wrong.jsonl", 2)
    token_route += " --solver bounded"
    capsys.readouterr()
    run(token_route + " --output tokens.jsonl")
    report = json.loads(capsys.readouterr().out.splitlines()[0])
    assert report["budget_unit"] == "tokens" and report["spent"] == 30
    assert read_jsonl("tokens.jsonl") == read_jsonl("fast.jsonl")
    run(token_route.replace("budget 30", "budget 29") + " --output skip.jsonl")
    assert read_jsonl("skip.jsonl")[0]["depth"] == 0
    for bad in (dict(id="x"), dict(ranking=["B", "A"]), dict(lengths=[10]), dict(lengths=[0, 10])):
        write_jsonl("lens.jsonl", [{**costs, **bad}])
        run(token_route + " --output wrong.jsonl", 2)
    assert not (tmp_path / "wrong.jsonl").exists()
    run(route + " --scored test.full --output replay.jsonl")
    run(route + " --model cpu.json --corpus corpus.jsonl --output live.jsonl")
    live = read_jsonl("live.jsonl")[0]
    assert live["ranking"] == ["B", "A"] and live["scored_pairs"] == 2
    assert live.pop("latency_ms") == 1 + live.pop("rerank_ms")
    assert read_jsonl("replay.jsonl") == [live]
    run(route + " --model cpu.json --output invalid.jsonl", 2)
    run(route + " --corpus corpus.jsonl --plan-only --output invalid.jsonl", 2)
    assert not (tmp_path / "invalid.jsonl").exists()

    # Refuse aliases of every input before reading a model or publishing outputs.
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    for name in ("dev.jsonl", "dev.base", "dev.full"):
        run(fit + f" --output ./{name}", 2)
    for name in ("router.json", "test.jsonl", "test.base", "test.full"):
        run(route + f" --scored test.full --output ./{name}", 2)
    for name in ("cpu.json", "corpus.jsonl"):
        run(route + f" --model cpu.json --corpus corpus.jsonl --output ./{name}", 2)
    run(route + " --plan-only --output ./router.json", 2)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
