"""Benchmark planning from fixed gain tables, optionally replaying BEIR caches."""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns

from ranklens_lab import read_jsonl, routing
from ranklens_lab.data import index_by_id, validate_queries, write_text
from ranklens_lab.metrics import score
from ranklens_lab.scalable import allocate_bounded

SEED = 42


def synthetic(size):
    rng = random.Random(SEED)
    return {
        f"q{i:06d}": {
            0: 0.0,
            2: rng.uniform(-0.05, 0.10),
            5: rng.uniform(-0.05, 0.20),
            10: rng.uniform(-0.05, 0.30),
        }
        for i in range(size)
    }


def measure(func, predictions, cap, repeats):
    func(predictions, budget=cap)  # warm-up
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        result = func(predictions, budget=cap)
        times.append((perf_counter_ns() - start) / 1e6)
    return result, dict(median_ms=median(times), times_ms=times)


def compare(name, predictions, repeats, *, exact, quality=None):
    cap = 3 * len(predictions)
    result, fast = measure(allocate_bounded, predictions, cap, repeats)
    fast.update(
        spent=result.spent,
        gain=result.gain,
        upper_bound=result.upper_bound,
        gap=result.gap,
        price=result.price,
        gap_per_query=result.gap / len(predictions),
    )
    if quality:
        fast["ndcg10"] = quality(result.plan)
    row = dict(name=name, queries=len(predictions), cap=cap, bounded=fast)
    if exact:
        plan, dp = measure(routing.allocate, predictions, cap, repeats)
        dp.update(
            spent=sum(plan.values()),
            gain=math.fsum(predictions[q][d] for q, d in plan.items()),
            differing_choices=sum(d != result.plan[q] for q, d in plan.items()),
        )
        if quality:
            dp["ndcg10"] = quality(plan)
        if not result.gain - 1e-10 <= dp["gain"] <= result.upper_bound + 1e-10:
            raise ValueError("Exact solver and certificate disagree")
        row["exact"] = dp
    return row


def benchmark(folder, repeats):
    def load(split):
        return tuple(
            read_jsonl(folder / split / f"{key}.jsonl") for key in ("queries", "bm25", "full")
        )

    model = routing.fit_router(*load("dev"))
    queries, base, full = load("test")
    predictions = routing.predict(model, validate_queries(queries), base)
    labels = index_by_id(queries)

    def quality(plan):
        run = routing.replay(base, full, plan)
        return fmean(score(labels[r["id"]]["qrels"], r["ranking"], 10)["ndcg"] for r in run)

    return compare(folder.name, predictions, repeats, exact=True, quality=quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="root from prepare_study.py")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, help="write raw JSON here instead of stdout")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    results = [
        compare("synthetic", synthetic(n), args.repeats, exact=n == 1000)
        for n in (1000, 10_000, 100_000)
    ]
    if args.runs:
        for dataset in ("scifact", "nfcorpus", "fiqa"):
            results.append(benchmark(args.runs / dataset, args.repeats))
    report = dict(
        python=platform.python_version(),
        os=platform.system(),
        seed=SEED,
        repeats=args.repeats,
        results=results,
    )
    payload = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        write_text(args.output, payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
