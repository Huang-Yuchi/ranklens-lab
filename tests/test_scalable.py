"""Check the integer plan and the LP certificate against independent oracles."""

import csv
import json
import math
import random
import runpy
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import fmean, median

import pytest

from ranklens_lab.routing import allocate
from ranklens_lab.scalable import allocate_bounded

ROOT = Path(__file__).resolve().parents[1]


def _dual(tables, cap):
    """Minimize the piecewise linear dual at all of its possible breakpoints."""
    prices = {Fraction(0)}
    for table in tables:
        for (a, x), (b, y) in combinations(table.items(), 2):
            price = (y - x) / (b - a)
            if price > 0:
                prices.add(price)
    return min(
        (
            p * cap + sum(max(y - p * d for d, y in table.items()) for table in tables),
            p,
        )
        for p in prices
    )[0]


def _check_certificate(data, cap):
    result = allocate_bounded(data, budget=cap)
    assert result.plan.keys() == data.keys()
    assert result.spent == sum(result.plan.values()) <= cap
    gain = sum(Fraction(data[q][d]) for q, d in result.plan.items())
    tables = [{d: Fraction(y) for d, y in t.items() if d <= cap} for t in data.values()]
    optimum = max(
        sum(t[d] for t, d in zip(tables, choice, strict=True))
        for choice in product(*tables)
        if sum(choice) <= cap
    )
    lp = _dual(tables, cap)
    assert gain <= optimum <= lp
    assert result.gain == float(gain)
    for x, true in [(result.upper_bound, lp), (result.gap, lp - gain)]:
        # Outward rounding by at most one unit, even for subnormal values.
        assert Fraction(math.nextafter(x, -math.inf)) < true <= Fraction(x)
    reversed_data = {q: dict(reversed(t.items())) for q, t in reversed(data.items())}
    assert result == allocate_bounded(reversed_data, budget=cap)
    return result


def test_dual_certificate_and_primal_feasibility():
    rng = random.Random(499)
    for _ in range(80):
        data = {
            f"q{i}": {0: 0, **{d: rng.randint(-4, 10) / 10 for d in (2, 3, 5)}} for i in range(4)
        }
        _check_certificate(data, rng.randint(0, 24))


def test_vs_reference_dp_outside_repair_window():
    rng = random.Random(303)
    for _ in range(25):
        data = {
            str(i): {0: 0, **{d: rng.randint(-2, 15) / 16 for d in (2, 5, 10, 15)}}
            for i in range(65)
        }
        cap = rng.randint(50, 480)
        selected = allocate(data, budget=cap)
        optimum = sum(data[q][d] for q, d in selected.items())
        result = allocate_bounded(data, budget=cap)
        assert result.spent <= cap
        assert result.gain <= optimum <= result.upper_bound
        assert optimum - result.gain <= result.gap


def test_above_dp_capacity_and_deterministic_ties():
    predictions = {f"q{i:05}": {0: 0, 2: 1} for i in reversed(range(10_000))}
    with pytest.raises(ValueError, match="DP too large"):
        allocate(predictions, budget=15_000)
    result = allocate_bounded(predictions, budget=15_000)
    assert result.gain == result.upper_bound == 7500
    assert result.spent == 15_000 and result.gap == 0
    assert result.plan["q07499"] == 2 and result.plan["q07500"] == 0
    # A leftover pair should keep the original tie break, even during repair.
    assert allocate_bounded(predictions, budget=15_001).plan == result.plan


def test_local_repair_keeps_efficient_choices_below_envelope():
    result = _check_certificate({"x": {0: 0, 2: 0.38, 5: 1}, "y": {0: 0, 3: 0.75}}, 5)
    assert result.plan == {"x": 2, "y": 3}
    assert result.price == 0.2
    trap = {"x": {0: 0, 3: 0.6}, "y": {0: 0, 2: 0.35}, "z": {0: 0, 2: 0.35}}
    assert _check_certificate(trap, 4).plan == {"x": 0, "y": 2, "z": 2}


def test_bounded_can_miss_integer_optimum_and_reports_the_gap():
    trap = {"x": {0: 0, 300: 0.6}, "y": {0: 0, 200: 0.35}, "z": {0: 0, 200: 0.35}}
    result = _check_certificate(trap, 400)
    assert result.spent == 300 and result.gain == 0.6
    assert result.gap == pytest.approx(0.175)
    assert result.upper_bound == pytest.approx(0.775)


def test_deep_prefix_and_subnormal_gains_survive_rounding():
    n = 2**60
    assert 1 / n == 1 / (n + 1)
    result = _check_certificate({"a": {0: 0, n + 1: 1}, "b": {0: 0, n: 1}}, n + 1)
    assert result.spent == n and result.gap > 0
    tiny = math.nextafter(0.0, math.inf)
    data = {"q": {0: 0, 2: tiny}, "r": {0: 0, 2: 1}}
    result = _check_certificate(data, 4)
    assert result.gain == 1 and result.gap == 0 and result.upper_bound > 1
    assert _check_certificate(data, 3).gap == tiny


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {"": {0: 0}},
        {" x": {0: 0}},
        {42: {0: 0}},
        {"q": {}},
        {"q": {0: False}},
        {"q": {0: 0, 1: 1}},
        {"q": {0: 0, 3: math.inf}},
        {"q": {0: 0, 3: math.nan}},
        {"q": {0: 0, "2": 1}},
        {"q": {0: 1}},
        {"q": {0: 0, **dict.fromkeys(range(2, 35), 0)}},
    ],
)
def test_invalid_data_rejected_even_with_zero_budget(data):
    with pytest.raises(ValueError):
        allocate_bounded(data, budget=0)


@pytest.mark.parametrize("cap", [None, True, -1, "2", 1.5])
def test_invalid_budget(cap):
    with pytest.raises(ValueError):
        allocate_bounded({"q": {0: 0}}, budget=cap)


def test_benchmark_record_matches_query_ledger_and_synthetic_replay():
    record = json.loads((ROOT / "docs/scaling.json").read_text(encoding="utf8"))
    synthetic = runpy.run_path(str(ROOT / "scripts/scale.py"))["synthetic"]
    with (ROOT / "docs/paired.csv").open(encoding="utf8") as f:
        ledger = [r for r in csv.DictReader(f) if r["policy"] == "learned"]
    for row in record["results"]:
        assert row["cap"] == 3 * row["queries"]
        fast = row["bounded"]
        assert fast["spent"] <= row["cap"]
        for solver in ("bounded", "exact"):
            if solver in row:
                log = row[solver]
                assert len(log["times_ms"]) == record["repeats"]
                assert median(log["times_ms"]) == log["median_ms"]
        if row["name"] == "synthetic":
            if row["queries"] == 1000:
                result = allocate_bounded(synthetic(1000), budget=row["cap"])
                assert result.gain == fast["gain"]
                assert result.gap == fast["gap"]
        else:
            queries = [r for r in ledger if r["dataset"] == row["name"]]
            assert len(queries) == row["queries"]
            assert row["exact"]["differing_choices"] == 0
            assert row["exact"]["ndcg10"] == fast["ndcg10"]
            assert fast["spent"] == sum(int(r["pairs"]) for r in queries)
            assert fast["ndcg10"] == fmean(float(r["ndcg10"]) for r in queries)
