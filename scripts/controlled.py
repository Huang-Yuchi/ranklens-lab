"""Distinguish prioritization, prefix choice, model class and optimizer in saved runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

from ranklens_lab import read_jsonl, routing
from ranklens_lab.data import index_by_id, validate_queries, write_text

if __package__:
    from . import transfer
else:
    import transfer

SEEDS = (42, 11711, 2026, 109, 31415)
NETWORKS = tuple(f"mlp{s}" for s in SEEDS)
DEPTHS = (2, 5, 10)
SHUFFLE, WIDTH, RATE = 42, 30, 3
DRAWS = 8000
TESTS = (
    ("mlp_dp", "ridge_dp"),
    ("ridge_ten", "gap_ten"),
    ("mlp_ten", "gap_ten"),
    ("mlp_ten", "ridge_ten"),
    ("ridge_flex", "ridge_ten"),
    ("mlp_flex", "mlp_ten"),
    ("ridge_dp", "ridge_swap"),
    ("mlp_dp", "mlp_swap"),
    ("ridge_dp", "ridge_greedy"),
    ("mlp_dp", "mlp_greedy"),
)


def calibrate(root, names):
    from ranklens_lab.mlp import fit_mlp

    tables = [[], [], []]
    for name in names:
        for rows, part in zip(tables, ("queries", "bm25", "full"), strict=True):
            for row in read_jsonl(root / name / "dev" / f"{part}.jsonl"):
                # Preserve IDs within a domain to catch calibration/test collisions.
                if len(names) > 1:
                    row = {**row, "id": name + "/" + row["id"]}
                rows.append(row)
    models = {"ridge": routing.fit_router(*tables, depths=DEPTHS, k=10, alpha=20)}
    for seed in SEEDS:
        models[f"mlp{seed}"] = fit_mlp(*tables, depths=DEPTHS, k=10, seed=seed)
    if len({m["n_train"] for m in models.values()}) != 1:
        raise ValueError("calibration sizes differ")
    return models


def exact_spend(gains, target):
    """Diagnostic equality constraint. Even negative actions may be required."""
    states = {0: (0.0, ())}
    ids = sorted(gains)
    for q in ids:
        new = {}
        for used, (value, plan) in states.items():
            for depth, gain in gains[q].items():
                spend = used + depth
                if spend <= target and (spend not in new or value + gain > new[spend][0]):
                    new[spend] = (value + gain, (*plan, depth))
        states = new
    if target not in states:
        raise ValueError("infeasible target")
    return dict(zip(ids, states[target][1], strict=True))


def greedy(gains, cap):
    """Take the single highest positive gain per pair, then lock that query."""
    plan = dict.fromkeys(gains, 0)
    offers = sorted(
        (-gain / d, d, q)
        for q, actions in gains.items()
        for d, gain in actions.items()
        if d and gain > 0
    )
    for _, depth, q in offers:
        if not plan[q] and depth <= cap:
            plan[q] = depth
            cap -= depth
    return plan


def choose(batch, base, predictions):
    """No access to labels or reranker scores. Clipped menus can differ on NFCorpus."""
    cap = RATE * len(batch)

    def gap(q):
        scores = base[q].get("scores", [])
        return (scores[0] - scores[1] if len(scores) >= 2 else math.inf, q)

    # Restrict binary and exact-spend controls to full pools. Other queries
    # still count in the mean with their original rankings.
    eligible = [q for q in batch if len(base[q]["ranking"]) == 10]
    slots = min(len(eligible), cap // 10)

    def ten(order):
        return {**dict.fromkeys(batch, 0), **dict.fromkeys(order[:slots], 10)}

    plans = {"gap_ten": ten(sorted(eligible, key=gap))}
    for name, table in predictions.items():
        gains = {q: table[q] for q in batch}
        binary = ten(sorted(eligible, key=lambda q: (-gains[q][10], q)))
        flex = {
            **dict.fromkeys(batch, 0),
            **exact_spend({q: gains[q] for q in eligible}, slots * 10),
        }
        native = routing.allocate(gains, budget=cap)
        swapped = {}
        groups = defaultdict(list)
        for q in sorted(batch, key=gap):
            groups[tuple(sorted(gains[q]))].append(q)
        for ids in groups.values():
            depths = sorted((native[q] for q in ids), reverse=True)
            swapped.update(zip(ids, depths, strict=True))
        heuristic = greedy(gains, cap)

        def forecast(plan, matrix=gains):
            return math.fsum(matrix[q][d] for q, d in plan.items())

        if forecast(native) + 1e-10 < max(map(forecast, (binary, flex, heuristic, swapped))):
            raise RuntimeError("DP objective below a feasible alternative")
        if forecast(flex) + 1e-10 < forecast(binary):
            raise RuntimeError("flexible objective worse than its binary subset")
        plans.update(
            {
                name + "_ten": binary,
                name + "_flex": flex,
                name + "_dp": native,
                name + "_swap": swapped,
                name + "_greedy": heuristic,
            }
        )
    if any(sum(plan.values()) > cap for plan in plans.values()):
        raise RuntimeError("exceeded budget")
    return plans


def paired(blocks):
    """Each block is (query count, SUM of paired differences in the batch)."""
    rng = random.Random(SHUFFLE)

    def delta(sample):
        return math.fsum(y for _, y in sample) / sum(n for n, _ in sample)

    boots = sorted(delta(rng.choices(blocks, k=len(blocks))) for _ in range(DRAWS))
    # Two-sided paired swaps of entire batches. Zero differences cancel.
    values = [v for _, v in blocks if v]
    observed = abs(math.fsum(values))
    if len(values) <= 14:
        sums = [0.0]
        for v in values:
            sums = [s + sign * v for s in sums for sign in (-1, 1)]
        p = sum(abs(s) + 1e-12 >= observed for s in sums) / len(sums)
    else:
        rng = random.Random(SHUFFLE)
        hits = 0
        for _ in range(16383):
            stat = sum(v if rng.getrandbits(1) else -v for v in values)
            hits += abs(stat) + 1e-12 >= observed
        p = (hits + 1) / 16384
    return {
        "delta": delta(blocks),
        "ci95": [boots[DRAWS // 40 - 1], boots[39 * DRAWS // 40 - 1]],
        "p_swap": p,
    }


def adjust(results):
    ordered = sorted(
        (r for ds in results.values() for r in ds["contrasts"].values()),
        key=lambda r: r["p_swap"],
    )
    prev = 0.0
    for i, r in enumerate(ordered):
        prev = max(prev, min(1.0, (len(ordered) - i) * r["p_swap"]))
        r["p_holm"] = prev


def experiment(name, folder, models, writer, first):
    queries = read_jsonl(folder / "queries.jsonl")
    baseline = read_jsonl(folder / "bm25.jsonl")
    base = index_by_id(baseline)
    if any(len(r["ranking"]) > 10 for r in baseline):
        raise ValueError("expected at most ten candidates")
    if name in transfer.TARGETS and any(q in r["ranking"] for q, r in base.items()):
        raise ValueError("self-match in transfer data")
    texts = validate_queries(queries)
    gains = {m: routing.predict(model, texts, baseline) for m, model in models.items()}
    ids = sorted(base)
    random.Random(SHUFFLE).shuffle(ids)
    batches = [ids[start : start + WIDTH] for start in range(0, len(ids), WIDTH)]
    plans = [choose(batch, base, gains) for batch in batches]
    # Only open the target score cache after all plans have been frozen.
    utility = transfer.prefix_values(queries, baseline, read_jsonl(folder / "full.jsonl"))
    policies = list(plans[0])
    if first:
        writer.writerow(
            ["dataset", "row", "batch", "pool", "ndcg0", "ndcg2", "ndcg5", "ndcg10", *policies]
        )
    scores = defaultdict(list)
    costs = defaultdict(list)
    for i, (batch, plan) in enumerate(zip(batches, plans, strict=True)):
        for j, q in enumerate(batch):
            writer.writerow(
                [
                    name,
                    i * WIDTH + j,
                    i,
                    len(base[q]["ranking"]),
                    *(utility[q][transfer.cost(base[q], d)] for d in (0, *DEPTHS)),
                    *(plan[p][q] for p in policies),
                ]
            )
        for p in policies:
            scores[p].append(math.fsum(utility[q][plan[p][q]] for q in batch))
            costs[p].append(sum(plan[p].values()))

    summary = {
        p: {"ndcg": math.fsum(scores[p]) / len(ids), "pairs": sum(costs[p])} for p in policies
    }
    for suffix in ("ten", "dp", "flex", "swap", "greedy"):
        keys = [m + "_" + suffix for m in NETWORKS]
        avg = "mlp_" + suffix
        scores[avg] = [fmean(scores[k][i] for k in keys) for i in range(len(batches))]
        means = [summary[k]["ndcg"] for k in keys]
        summary[avg] = {
            "ndcg": fmean(means),
            "seed_sd": stdev(means),
            "pairs": fmean(summary[k]["pairs"] for k in keys),
        }
    comparisons = {
        f"{a}-{b}": paired(
            [(len(batch), scores[a][i] - scores[b][i]) for i, batch in enumerate(batches)]
        )
        for a, b in TESTS
    }
    return {
        "calibration": models["ridge"]["n_train"],
        "queries": len(ids),
        "batches": len(batches),
        "eligible_ten": sum(len(r["ranking"]) == 10 for r in baseline),
        "policies": summary,
        "contrasts": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    results = {}
    for name in transfer.SOURCES:
        models = calibrate(args.sources, [name])
        results[name] = experiment(name, args.sources / name / "test", models, writer, not results)
        print(name, results[name]["policies"]["mlp_dp"], flush=True)
    models = calibrate(args.sources, transfer.SOURCES)
    for name in transfer.TARGETS:
        results[name] = experiment(name, args.targets / name, models, writer, False)
        print(name, results[name]["policies"]["mlp_dp"], flush=True)
    adjust(results)
    report = {
        "shuffle": SHUFFLE,
        "batch": WIDTH,
        "rate": RATE,
        "seeds": SEEDS,
        "bootstrap_draws": DRAWS,
        "ledger_sha256": hashlib.sha256(buf.getvalue().encode()).hexdigest(),
        "datasets": results,
    }
    write_text(args.out / "controlled.csv", buf.getvalue())
    write_text(args.out / "controlled.json", json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
