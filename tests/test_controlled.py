"""Independent ledger checks for the paired component experiments, without torch."""

import csv
import hashlib
import importlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, stdev

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
N = {"scifact": 300, "nfcorpus": 323, "fiqa": 648, "arguana": 1406, "scidocs": 1000}
MODELS = ("ridge", "mlp42", "mlp11711", "mlp2026", "mlp109", "mlp31415")
VARIANTS = ("ten", "flex", "dp", "swap", "greedy")


@pytest.fixture
def ablation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("controlled")


def test_exact_spend_forces_even_unattractive_actions(ablation):
    gains = {
        "a": {0: 0, 2: 0.1, 5: -0.2, 10: -0.5},
        "b": {0: 0, 2: 0.1, 5: -0.2, 10: -0.6},
    }
    for target in range(21):
        feasible = [
            sum(gains[q][d] for q, d in zip(gains, ds, strict=True))
            for ds in itertools.product(*gains.values())
            if sum(ds) == target
        ]
        if not feasible:
            with pytest.raises(ValueError, match="infeasible"):
                ablation.exact_spend(gains, target)
            continue
        plan = ablation.exact_spend(gains, target)
        assert sum(plan.values()) == target
        assert sum(gains[q][d] for q, d in plan.items()) == pytest.approx(max(feasible))


def test_disagreement_and_clipped_menus(ablation):
    # The binary ranker prefers b, the gap prefers a, and c cannot spend ten.
    base = {
        q: {"ranking": list(range(n)), "scores": [gap] + [0] * (n - 1)}
        for q, n, gap in [("a", 10, 1), ("b", 10, 3), ("c", 4, 0), ("d", 0, 0)]
    }
    gains = {
        "a": {0: 0, 2: 0.1, 5: 0.4, 10: 0.5},
        "b": {0: 0, 2: 0.1, 5: 0.5, 10: 0.6},
        "c": {0: 0, 2: 0.1, 4: 0.6},
        "d": {0: 0},
    }
    plans = ablation.choose(list(base), base, {"ridge": gains})
    assert plans["gap_ten"]["a"] == plans["ridge_ten"]["b"] == 10
    assert plans["ridge_flex"] == dict(a=5, b=5, c=0, d=0)
    assert plans["ridge_swap"]["c"] == plans["ridge_dp"]["c"] == 4
    assert all(plan["d"] == 0 and sum(plan.values()) <= 12 for plan in plans.values())


def test_paired_whole_batch_signs_query_weights_and_holm(ablation):
    same = ablation.paired([(2, 0), (9, 0)])
    assert same == {"delta": 0, "ci95": [0, 0], "p_swap": 1}
    positive = ablation.paired([(30, 1), (1, 0.5), (10, 1.5)])
    assert positive["delta"] == pytest.approx(3 / 41)
    assert positive["p_swap"] == 2 / 8
    tests = [{"p_swap": p} for p in [0.01, 0.011, 0.5]]
    ablation.adjust(
        {"a": {"contrasts": {"p": tests[1]}}, "b": {"contrasts": {"q": tests[2], "r": tests[0]}}}
    )
    assert [r["p_holm"] for r in tests] == pytest.approx([0.03, 0.03, 0.5])


@pytest.fixture(scope="module")
def ledger():
    report = json.loads((DOCS / "controlled.json").read_text(encoding="utf-8"))
    raw = (DOCS / "controlled.csv").read_text(encoding="utf-8")
    assert hashlib.sha256(raw.encode()).hexdigest() == report["ledger_sha256"]
    assert (report["shuffle"], report["batch"], report["rate"]) == (42, 30, 3)
    assert report["seeds"] == [42, 11711, 2026, 109, 31415]
    assert report["bootstrap_draws"] == 8000
    reader = csv.DictReader(raw.splitlines())
    policies = ["gap_ten"] + [m + "_" + v for m in MODELS for v in VARIANTS]
    assert reader.fieldnames == [
        "dataset",
        "row",
        "batch",
        "pool",
        "ndcg0",
        "ndcg2",
        "ndcg5",
        "ndcg10",
        *policies,
    ]
    rows = defaultdict(list)
    for r in reader:
        rows[r["dataset"]].append(r)
    assert set(rows) == set(report["datasets"]) == set(N)
    tests = sorted(
        [v for ds in report["datasets"].values() for v in ds["contrasts"].values()],
        key=lambda x: x["p_swap"],
    )
    assert len(tests) == 50
    running = 0.0
    for i, test in enumerate(tests):
        running = max(running, (len(tests) - i) * test["p_swap"])
        assert test["p_holm"] == pytest.approx(min(running, 1))
    return report["datasets"], policies, rows


@pytest.mark.parametrize("name", N)
def test_cost_and_quality_from_observed_prefixes(ledger, name):
    datasets, policies, grouped = ledger
    data = datasets[name]
    rows = grouped[name]
    assert len(rows) == data["queries"] == N[name]
    assert data["batches"] == math.ceil(len(rows) / 30)
    assert sum(int(r["pool"]) == 10 for r in rows) == data["eligible_ten"]
    values, counts = defaultdict(list), Counter()
    for i, r in enumerate(rows):
        assert int(r["row"]) == i and int(r["batch"]) == i // 30
        n = int(r["pool"])
        assert 0 <= n <= 10
        lookup = {}
        for d in (0, 2, 5, 10):
            actual = min(d, n) if n > 1 else 0
            value = float(r[f"ndcg{d}"])
            assert lookup.setdefault(actual, value) == value
            assert 0 <= value <= 1
        for p in policies:
            choice = int(r[p])
            values[p].append(lookup[choice])
            counts[p] += choice
    for i in range(0, len(rows), 30):
        group = rows[i : i + 30]
        cap = 3 * len(group)
        slots = min(cap // 10, sum(int(r["pool"]) == 10 for r in group))
        costs = {p: [int(r[p]) for r in group] for p in policies}
        for p, depths in costs.items():
            assert sum(depths) <= cap
            if p.endswith(("_ten", "_flex")):
                assert sum(depths) == slots * 10
                assert all(int(r["pool"]) == 10 or not int(r[p]) for r in group)
            if p.endswith("_ten"):
                assert set(depths) <= {0, 10}
        for model in MODELS:
            assert sorted(costs[model + "_swap"]) == sorted(costs[model + "_dp"])

    means = {p: fmean(values[p]) for p in policies}
    for suffix in VARIANTS:
        key = "mlp_" + suffix
        keys = [m + "_" + suffix for m in MODELS[1:]]
        means[key] = fmean(means[p] for p in keys)
        counts[key] = fmean(counts[p] for p in keys)
        assert data["policies"][key]["seed_sd"] == pytest.approx(stdev(means[p] for p in keys))
    assert set(data["policies"]) == set(means)
    for p, y in means.items():
        assert data["policies"][p]["ndcg"] == pytest.approx(y, abs=1e-12)
        assert data["policies"][p]["pairs"] == counts[p]
    assert len(data["contrasts"]) == 10
    for key, effect in data["contrasts"].items():
        a, b = key.split("-")
        assert effect["delta"] == pytest.approx(means[a] - means[b], abs=1e-12)
        assert 0 <= effect["p_swap"] <= effect["p_holm"] <= 1
        assert -1 <= effect["ci95"][0] <= effect["ci95"][1] <= 1


def test_transfer_plans_unchanged(ledger):
    _, _, rows = ledger
    with (DOCS / "transfer.csv").open(encoding="utf-8", newline="") as f:
        for original in csv.DictReader(f):
            r = rows[original["dataset"]][int(original["row"])]
            assert r["batch"] == original["batch"]
            assert r["ridge_dp"] == original["transfer_pairs"]
            assert r["gap_ten"] == original["gap_pairs"]
            assert float(r["ndcg" + r["ridge_dp"]]) == pytest.approx(
                float(original["transfer_ndcg"]), abs=1e-12
            )


def test_arguana_intervals_from_numeric_ledger(ledger):
    # Recompute the model and menu contrasts directly from anonymous rewards.
    # This dataset has a short terminal batch that must be query-weighted.
    datasets, _, rows = ledger
    batches = defaultdict(list)
    for row in rows["arguana"]:
        batches[row["batch"]].append(row)

    def gain(row, method):
        if method == "mlp_dp":
            return fmean(gain(row, m + "_dp") for m in MODELS[1:])
        return float(row["ndcg" + row[method]])

    for contrast in ("mlp_dp-ridge_dp", "ridge_flex-ridge_ten"):
        a, b = contrast.split("-")
        groups = [
            (len(group), math.fsum(gain(r, a) - gain(r, b) for r in group))
            for group in batches.values()
        ]
        estimates = []
        rng = random.Random(42)
        for _ in range(8000):
            sample = rng.choices(groups, k=len(groups))
            estimates.append(sum(x for _, x in sample) / sum(n for n, _ in sample))
        estimates.sort()
        effect = datasets["arguana"]["contrasts"][contrast]
        assert effect["ci95"] == pytest.approx([estimates[199], estimates[7799]], abs=1e-12)
