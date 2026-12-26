"""Independent checks for the portable nonlinear gain predictor."""

import asyncio
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from ranklens_lab import read_jsonl, routing, write_jsonl
from ranklens_lab.cli import main
from ranklens_lab.costs import plan_tokens
from ranklens_lab.mlp import fit_mlp
from ranklens_lab.scalable import allocate_bounded
from ranklens_lab.streaming import AsyncRouter


def _data():
    queries = [
        dict(id="dev0", query="pricing", qrels={"b": 1}),
        dict(id="dev1", query="terms of service", qrels={"a": 1}),
    ]
    base = [
        dict(id="dev0", ranking=list("abc"), scores=[1, 1, 1]),
        dict(id="dev1", ranking=list("abc"), scores=[9, 4, 1]),
    ]
    full = [dict(id=row["id"], ranking=list("bac"), scores=[3, 2, 1]) for row in base]
    return queries, base, full


def _portable():
    # Known hidden value tanh(1) and one independent linear head per action.
    model = routing.fit_router(*_data(), depths=[2, 5], k=1)
    del model["alpha"]
    model.update(
        format="ranklens_lab.router.mlp.v1",
        hidden=[dict(weights=[0] * 7, intercept=1)],
        heads=[dict(weights=[0.5], intercept=0.2), dict(weights=[-2], intercept=0)],
    )
    return model


def test_portable_model_realized_depth_clipping_and_budgets():
    model = _portable()
    live = [dict(id="t", ranking=list("abc"), scores=[10, 5, 2])]
    gains = routing.predict(model, {"t": "new"}, live)
    assert gains["t"] == pytest.approx({0: 0, 2: 0.5 * math.tanh(1) + 0.2, 3: -1})
    assert routing.allocate(gains, budget=3) == {"t": 2}
    assert allocate_bounded(gains, budget=3).plan == {"t": 2}
    assert plan_tokens(gains, {"t": [6, 5, 3]}, budget=10).plan == {"t": 0}
    assert plan_tokens(gains, {"t": [6, 5, 3]}, budget=11).plan == {"t": 2}
    single = [dict(id="t", ranking=["a"])]
    assert routing.predict(model, {"t": "new"}, single) == {"t": {0: 0}}


def test_portable_model_serves_live_requests():
    async def run():
        async with AsyncRouter(_portable(), lambda _: [1, 2], max_batch=1) as service:
            return await service.rerank("fresh", [("a", "foo", 5), ("b", "bar", 4)])

    assert asyncio.run(run()).ranking == ("b", "a")


def test_reject_corrupt_layers_and_fingerprints():
    model = _portable()
    for bad in (
        dict(model, hidden=None),
        dict(model, hidden=[]),
        dict(model, hidden=model["hidden"] * 257),
        dict(model, hidden=[dict(weights=[1], intercept=1)]),
        dict(model, hidden=[dict(weights=[0] * 7, intercept=math.inf)]),
        dict(model, heads=[dict(weights=[1, 2], intercept=0)] * 2),
        dict(model, heads=[dict(weights=[math.nan], intercept=0)] * 2),
        dict(model, heads=[dict(weights=[False], intercept=0)] * 2),
        dict(model, scale=[0] * 7),
        dict(model, fitted_ids=[]),
        dict(model, fitted_queries=[]),
    ):
        with pytest.raises(ValueError, match="router"):
            routing.predict(bad, {"test": "fresh"}, [dict(id="test", ranking=[])])


def test_split_guards_apply_even_to_non_rerankable_rows():
    model = _portable()
    row = [dict(id="q", ranking=[])]
    prompts = {"q": " ＴＥＲＭＳ  of\tservice "}
    with pytest.raises(ValueError, match="texts overlap"):
        routing.predict(model, prompts, row)
    assert routing.predict(model, prompts, row, allow_text_overlap=True) == {"q": {0: 0}}
    with pytest.raises(ValueError, match="IDs overlap"):
        routing.predict(
            model, {"dev0": "unseen"}, [dict(id="dev0", ranking=[])], allow_text_overlap=True
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"seed": False},
        {"seed": -1},
        {"seed": 2**63},
        {"hidden": 0},
        {"hidden": 257},
        {"epochs": 0},
        {"epochs": 0.5},
        {"lr": 0},
        {"lr": float("inf")},
        {"l2": float("nan")},
        {"l2": -1},
        {"k": True},
        {"depths": [2, 2]},
    ],
)
def test_mlp_rejects_invalid_options_before_import(bad):
    with pytest.raises(ValueError):
        fit_mlp(*_data(), **bad)


def test_missing_torch_partial_scoring_and_pool_mismatch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    q, base, full = _data()
    with pytest.raises(ImportError, match=r"ranklens-lab\[router\]"):
        fit_mlp(q, base, full)
    for changed in (dict(full[0], scored_pairs=2), dict(full[0], ranking=list("abd"))):
        with pytest.raises(ValueError):
            fit_mlp(q, base, [changed, full[1]])


def test_fit_shares_calibration_and_keeps_rng_local():
    torch = pytest.importorskip("torch")
    q, base, full = _data()
    # The singleton contributes no supervised example but remains blocked.
    q.append(dict(id="dev2", query="singleton", qrels={"outside": 1}))
    base.append(dict(id="dev2", ranking=["a"]))
    full.append(dict(id="dev2", ranking=["a"]))
    before = torch.get_rng_state().clone()
    a = fit_mlp(q, base, full, depths=(5, 2), k=1, seed=19, hidden=4)
    b = fit_mlp(q[::-1], base[::-1], full[::-1], depths=(2, 5), k=1, seed=19, hidden=4)
    c = fit_mlp(q, base, full, depths=(2, 5), k=1, seed=11, hidden=4)
    assert torch.equal(before, torch.get_rng_state())
    assert a == b and a["hidden"] != c["hidden"]
    assert a["training"]["mean_query_sse"] < 0.01
    assert len(a["hidden"]) == a["training"]["hidden"] == 4
    assert a["n_train"] == 2 and len(a["fitted_ids"]) == 3
    ridge = routing.fit_router(q, base, full, depths=(2, 5), k=1)
    for key in ("n_train", "features", "mean", "scale", "depths", "fitted_ids", "fitted_queries"):
        assert a[key] == ridge[key]


def test_distinct_heads_track_prefix_gains_on_a_short_pool():
    pytest.importorskip("torch")
    # Sorting [a,b] cannot surface c. Scoring the whole list places c first.
    model = fit_mlp(
        [dict(id="d", query="single", qrels={"c": 1})],
        [dict(id="d", ranking=list("abc"), scores=[7, 5, 2])],
        [dict(id="d", ranking=list("cab"), scores=[3, 2, 1])],
        k=1,
        depths=[10, 2],
        epochs=1,
    )
    live = [dict(id="t", ranking=list("abc"), scores=[7, 5, 2])]
    gains = routing.predict(model, {"t": "holdout"}, live)
    assert gains == {"t": {0: 0, 2: 0, 3: 1}}
    assert routing.allocate(gains, budget=2) == {"t": 0}
    assert routing.allocate(gains, budget=3) == {"t": 3}


def test_trained_json_runs_with_site_packages_disabled(tmp_path):
    pytest.importorskip("torch")
    model = fit_mlp(*_data(), k=1)
    path = tmp_path / "router.json"
    payload = json.dumps(model, allow_nan=False)
    assert "pricing" not in payload and "dev0" not in payload
    path.write_text(payload, encoding="utf-8")
    probe = """
import json, sys
sys.path.insert(0, sys.argv[1])
from ranklens_lab import routing
with open(sys.argv[2], encoding="utf-8") as stream:
    model = json.load(stream)
rows = [dict(id="t", ranking=list("abc"), scores=[1,1,1]),
        dict(id="u", ranking=list("abc"), scores=[9,4,1])]
print(json.dumps(routing.predict(model, {"t":"bills", "u":"how to buy"}, rows)))
assert "torch" not in sys.modules and "numpy" not in sys.modules
"""
    src = Path(routing.__file__).resolve().parents[1]
    result = subprocess.check_output([sys.executable, "-I", "-S", "-c", probe, str(src), str(path)])
    gains = json.loads(result)
    assert gains["t"]["2"] > 0.9 and gains["u"]["2"] < -0.9
    assert set(gains["t"]) == {"0", "2", "3"}


@pytest.fixture
def fit_args(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, rows in zip(("dev", "base", "full"), _data(), strict=True):
        write_jsonl(name, rows)
    return "fit-router --queries dev --baseline base --scored full -k 1 --output saved.json".split()


def test_cli_rejects_mixed_hyperparameters_and_missing_extra(fit_args, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    for options, message in (
        ("--predictor ridge --epochs 9", "MLP parameters"),
        ("--seed 42", "MLP parameters"),
        ("--predictor mlp --alpha 9", "--alpha"),
        ("--predictor mlp --hidden -1", "hidden"),
        ("--predictor mlp", "ranklens-lab[router]"),
    ):
        assert main(fit_args + options.split()) == 2
        assert message in capsys.readouterr().err
        assert not Path("saved.json").exists()


def test_cli_uses_mlp_settings_and_routes_unlabeled_requests(fit_args):
    pytest.importorskip("torch")
    flags = "--predictor mlp --seed 17 --hidden 8 --epochs 80 --lr 0.02 --l2 0.0001"
    assert main(fit_args + flags.split()) == 0
    model = json.loads(Path("saved.json").read_text(encoding="utf-8"))
    assert model["format"] == "ranklens_lab.router.mlp.v1"
    assert model["k"] == 1
    expected = dict(seed=17, hidden=8, epochs=80, lr=0.02, l2=0.0001)
    assert expected.items() <= model["training"].items()
    write_jsonl("prompts", [dict(id="t", query="fees"), dict(id="u", query="how to return")])
    write_jsonl("live", [dict(row, id=q) for row, q in zip(_data()[1], "tu", strict=True)])
    args = "route --router saved.json --queries prompts --baseline live --budget 2"
    assert main((args + " --solver bounded --plan-only --output plan").split()) == 0
    assert {r["id"]: r["depth"] for r in read_jsonl("plan")} == {"t": 2, "u": 0}
