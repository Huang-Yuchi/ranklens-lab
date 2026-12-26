"""Verify all transfer metrics and cluster intervals from the public numeric ledger."""

import csv
import json
import random
import runpy
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
N = {"arguana": 1406, "scidocs": 1000}
POLICIES = ("bm25", "fixed", "random", "gap", "transfer", "full", "oracle")


def read(name):
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def test_overview_and_crosscheck():
    raw = (DOCS / "results-data.js").read_text(encoding="utf-8")
    assert raw == runpy.run_path(str(ROOT / "scripts" / "results.py"))["render"]()
    checked = read("crosscheck.json")["datasets"]
    assert set(checked) == set(N) | {"nfcorpus", "fiqa", "scifact"}
    assert sum(s["queries"] for s in checked.values()) == 3677
    assert sum(s["rows"] for s in checked.values()) == 24468
    for name, s in checked.items():
        assert s["policies"] == (7 if name in N else 6)
        assert s["rows"] == s["queries"] * s["policies"]
        assert 0 <= s["max_abs_error"] < 1e-10


def _interval(batches, ref):
    blocks = []
    for group in batches.values():

        def total(key, rows=group):
            return sum(float(r[key + "_ndcg"]) for r in rows)

        blocks.append((total("transfer") - total(ref), len(group)))
    rng = random.Random(42)
    estimates = []
    for _ in range(8000):
        drawn = rng.choices(blocks, k=len(blocks))
        estimates.append(sum(y for y, _ in drawn) / sum(n for _, n in drawn))
    estimates.sort()
    return [estimates[49], estimates[7949]]


@pytest.mark.parametrize("name", N)
def test_transfer_population_budgets_and_estimates(name):
    data = read("transfer.json")
    assert (data["seed"], data["width"], data["rate"], data["calibration"]) == (42, 30, 3, 1591)
    stats = data["datasets"][name]
    assert stats["info"]["queries"] == N[name]
    with (DOCS / "transfer.csv").open(encoding="utf-8", newline="") as f:
        records = csv.DictReader(f)
        assert records.fieldnames == [
            "dataset",
            "row",
            "batch",
            *(p + t for p in POLICIES for t in ("_pairs", "_ndcg")),
        ]
        rows = [r for r in records if r["dataset"] == name]
    assert [int(r["row"]) for r in rows] == list(range(N[name]))
    batches = defaultdict(list)
    for r in rows:
        assert int(r["batch"]) == int(r["row"]) // 30
        batches[r["batch"]].append(r)
    assert len(batches) == stats["batches"]
    for p in POLICIES:
        values = [float(r[p + "_ndcg"]) for r in rows]
        assert all(0 <= v <= 1 for v in values)
        assert stats["ndcg"][p] == pytest.approx(fmean(values), abs=1e-12)
        assert stats["pairs"][p] == sum(int(r[p + "_pairs"]) for r in rows)
        for group in batches.values():
            costs = [int(r[p + "_pairs"]) for r in group]
            assert all(d == 0 or 2 <= d <= 10 for d in costs)
            if p != "full":
                assert sum(costs) <= 3 * len(group)
            if p in {"transfer", "gap", "random", "bm25"}:
                assert sum(float(r[p + "_ndcg"]) - float(r["oracle_ndcg"]) for r in group) <= 1e-10
    for ref in ("gap", "fixed"):
        actual = stats["contrasts"][ref]
        assert actual["delta"] == pytest.approx(stats["ndcg"]["transfer"] - stats["ndcg"][ref])
        assert actual["interval"] == pytest.approx(_interval(batches, ref), abs=1e-12)
    assert len(stats["sensitivity"]) == 30
    for p in ("gap", "random", "transfer"):
        assert fmean(r[p] for r in stats["sensitivity"]) == pytest.approx(
            stats["mean_sensitivity"][p]
        )


def test_tiny_transfer_batch_oracle_cannot_influence_online_plan():
    module = runpy.run_path(str(ROOT / "scripts" / "transfer.py"))
    base = {q: dict(id=q, ranking=list("abcd"), scores=[4, 3, 2, 1]) for q in "xyz"}
    gains = {q: {0: 0, 2: 0.05, 4: 0.1} for q in base}
    plan = module["choose"](list(base), base, gains, random.Random(42))
    assert "oracle" not in plan and sum(plan["transfer"].values()) <= 9
    assert plan["fixed"] == dict.fromkeys(base, 3)
    assert plan["gap"] == {"x": 4, "y": 4, "z": 0}
    assert plan["full"] == dict.fromkeys(base, 4)
