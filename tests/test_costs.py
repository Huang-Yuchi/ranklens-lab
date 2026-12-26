"""Reprice intact prefix actions, then certify against brute force in token units."""

import csv
import json
import random
import runpy
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import fmean

import pytest

from ranklens_lab import read_jsonl
from ranklens_lab.costs import plan_tokens
from ranklens_lab.scalable import allocate_bounded

ROOT = Path(__file__).resolve().parents[1]


def test_prefix_costs_include_every_candidate_and_preserve_depth():
    forecasts = {
        "short": {0: 0, 2: 0.4, 3: 0.7},
        "long": {0: 0, 2: 0.8},
        "empty": {0: 0},
        "one": {0: 0},
    }
    lengths = {"short": [20, 30, 40, 50], "long": [60, 50], "empty": [], "one": [12]}
    assert allocate_bounded(forecasts, budget=3).plan["long"] == 2
    plan = plan_tokens(forecasts, lengths, budget=90)
    assert plan.plan == {"short": 3, "long": 0, "empty": 0, "one": 0}
    assert plan.spent == 90 and plan.gain == 0.7 and plan.gap == 0
    assert plan_tokens(forecasts, lengths, budget=89).spent == 50
    assert plan_tokens(forecasts, lengths, budget=0).spent == 0


def test_random_integer_budget_against_exhaustive_solver():
    rng = random.Random(234)
    for _ in range(100):
        gains = {
            str(i): {0: 0, **{d: rng.randrange(-2, 9) / 8 for d in (2, 3, 5)}} for i in range(4)
        }
        lengths = {q: [rng.randint(1, 256) for _ in range(5)] for q in gains}
        cap = rng.randint(0, 3000)
        result = plan_tokens(gains, lengths, budget=cap)

        def cost(plan, lengths=lengths):
            return sum(sum(lengths[q][:d]) for q, d in plan.items())

        def value(plan, gains=gains):
            return sum(Fraction(gains[q][d]) for q, d in plan.items())

        optimum = max(
            value(plan)
            for choices in product(*gains.values())
            if cost(plan := dict(zip(gains, choices, strict=True))) <= cap
        )
        assert cost(result.plan) == result.spent <= cap
        assert value(result.plan) == result.gain
        assert result.gain <= optimum <= result.upper_bound
        assert 0 <= optimum - value(result.plan) <= result.gap


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"x": [1, 1]},
        {"q": [1, 1], "x": []},
        {"q": [1]},
        {"q": (1, 1)},
        *({"q": [1, 2, n]} for n in (True, 0, -1, "5", 1.5, None)),
    ],
)
def test_invalid_lengths_rejected_even_when_budget_is_zero(bad):
    with pytest.raises(ValueError, match="length"):
        plan_tokens({"q": {0: 0, 2: 0.4}}, bad, budget=0)


@pytest.mark.parametrize("gains", [{}, {0: 0, 1: 1}, {0: 0, -2: 1}, {0: 0, 2.0: 1}])
def test_depth_keys_validated_before_indexing(gains):
    with pytest.raises(ValueError):
        plan_tokens({"q": gains}, {"q": [10, 10]}, budget=100)


def test_measurement_alignment_and_truncation_contract(tmp_path):
    tools = runpy.run_path(str(ROOT / "scripts/token_budget.py"))
    baseline = [{"id": "x", "ranking": []}, {"id": "y", "ranking": ["a", "b"]}]

    def tokenizer(queries, docs, **kwargs):
        assert queries == ["query", "query"]
        assert docs == ["first", "second"]
        assert kwargs == dict(
            max_length=256, truncation=True, padding=False, add_special_tokens=True
        )
        return {"input_ids": [[1] * 256, [2] * 13]}

    lengths = tools["measure_lengths"](
        tokenizer, {"x": "empty", "y": "query"}, {"b": "second", "a": "first"}, baseline
    )
    assert lengths == {"x": [], "y": [256, 13]}
    path = tmp_path / "costs" / "study.jsonl"
    tools["lengths_file"](path, baseline, lengths)
    assert read_jsonl(path) == [dict(r, lengths=lengths[r["id"]]) for r in baseline]


def test_summary_consistent_with_published_study():
    record = json.loads((ROOT / "docs/tokens.json").read_text(encoding="utf8"))
    assert record["max_length"] == 256
    with (ROOT / "docs/paired.csv").open(encoding="utf8") as f:
        ledger = list(csv.DictReader(f))
    assert {r["dataset"] for r in record["results"]} == {"scifact", "fiqa", "nfcorpus"}
    for r in record["results"]:
        cap = r["token_cap"]
        assert r["pair_cap"] == r["queries"] * 3
        assert r["pair_solver_changes"] == 0
        assert r["fixed"]["tokens"] == cap
        assert r["token_policy"]["tokens"] <= cap
        assert r["matched_pair_policy"]["pairs"] <= r["fixed"]["pairs"]
        assert r["forecast_sum"] <= r["upper_bound"]
        assert r["upper_bound"] - r["forecast_sum"] == pytest.approx(r["max_forecast_regret"])
        for key in ("fixed", "pair_policy", "matched_pair_policy", "token_policy"):
            assert r[key]["over_budget"] == max(0, r[key]["tokens"] - cap)
        for key, policy in [("fixed", "fixed"), ("pair_policy", "learned")]:
            items = [x for x in ledger if x["dataset"] == r["dataset"] and x["policy"] == policy]
            assert len(items) == r["queries"]
            assert sum(int(x["pairs"]) for x in items) == r[key]["pairs"]
            assert fmean(float(x["ndcg10"]) for x in items) == r[key]["ndcg10"]
