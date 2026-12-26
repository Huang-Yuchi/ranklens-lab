"""Evaluate a frozen source router on two unseen collections. See docs/transfer-protocol.md."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from pathlib import Path
from statistics import fmean

from ranklens_lab import read_jsonl, routing
from ranklens_lab.data import index_by_id, read_json, validate_queries, write_text
from ranklens_lab.metrics import score

SOURCES = ("nfcorpus", "scifact", "fiqa")
TARGETS = ("arguana", "scidocs")
POLICIES = ("bm25", "fixed", "random", "gap", "transfer", "full", "oracle")
RATE = 3
WIDTH = 30
SEED = 42


def pooled(root):
    tables = [[], [], []]
    for name in SOURCES:
        folder = root / name / "dev"
        for rows, part in zip(tables, ("queries", "bm25", "full"), strict=True):
            for r in read_jsonl(folder / f"{part}.jsonl"):
                rows.append({**r, "id": name + "/" + r["id"]})
    return routing.fit_router(*tables, depths=(2, 5, 10), alpha=20.0, k=10)


def cost(row, d):
    n = min(d, len(row["ranking"]))
    return n if n >= 2 else 0


def prefix_values(queries, base, full):
    """Offline outcomes, kept separate from policy inputs."""
    labels = index_by_id(queries)
    utility = {r["id"]: {} for r in base}
    for depth in (0, 2, 3, 5, 10):
        plan = {r["id"]: cost(r, depth) for r in base}
        for r in routing.replay(base, full, plan):
            q = r["id"]
            y = score(labels[q]["qrels"], r["ranking"], 10)
            if not y:
                raise ValueError("The study requires at least one positive per query")
            utility[q][plan[q]] = y["ndcg"]
    return utility


def fill(ids, base, cap):
    plan = dict.fromkeys(ids, 0)
    for q in ids:
        n = cost(base[q], 10)
        if n <= cap:
            plan[q] = n
            cap -= n
    return plan


def choose(ids, base, gains, rng):
    """Only first-stage evidence and frozen predictions enter live policies."""
    cap = RATE * len(ids)

    def gap(q):
        scores = base[q].get("scores", [])
        return (scores[0] - scores[1] if len(scores) >= 2 else float("inf"), q)

    random_order = ids.copy()
    rng.shuffle(random_order)
    return dict(
        bm25=dict.fromkeys(ids, 0),
        fixed={q: cost(base[q], RATE) for q in ids},
        random=fill(random_order, base, cap),
        gap=fill(sorted(ids, key=gap), base, cap),
        transfer=routing.allocate({q: gains[q] for q in ids}, budget=cap),
        full={q: cost(base[q], 10) for q in ids},
    )


def run(seed, base, gains, utility, *, ledger=None, name=None):
    ids = sorted(base)
    rng = random.Random(seed)
    rng.shuffle(ids)
    results = []
    for start in range(0, len(ids), WIDTH):
        batch = ids[start : start + WIDTH]
        plans = choose(batch, base, gains, rng)
        if ledger is not None:
            # Compare with hindsight only after the deployable plans are locked.
            true = {q: {d: utility[q][d] - utility[q][0] for d in gains[q]} for q in batch}
            plans["oracle"] = routing.allocate(true, budget=RATE * len(batch))
        totals = {
            p: sum(utility[q][depth] for q, depth in plan.items()) for p, plan in plans.items()
        }
        pairs = {p: sum(plan.values()) for p, plan in plans.items()}
        if any(n > RATE * len(batch) for p, n in pairs.items() if p != "full"):
            raise RuntimeError("Budget exceeded")
        results.append((len(batch), totals, pairs))
        if ledger is not None:
            for i, q in enumerate(batch, start):
                row = [name, i, start // WIDTH]
                for p in POLICIES:
                    d = plans[p][q]
                    row.extend((d, utility[q][d]))
                ledger.writerow(row)
    return results


def contrast(results, ref, draws=8000):
    rng = random.Random(SEED)
    stats = [(n, y["transfer"] - y[ref]) for n, y, _ in results]

    def delta(rows):
        return sum(t for _, t in rows) / sum(n for n, _ in rows)

    values = sorted(delta(rng.choices(stats, k=len(stats))) for _ in range(draws))
    # Two-sided 98.75%, nearest-rank empirical quantiles.
    return dict(
        delta=delta(stats), interval=[values[draws // 160 - 1], values[draws * 159 // 160 - 1]]
    )


def experiment(folder, model, ledger):
    info = read_json(folder / "info.json")
    queries = read_jsonl(folder / "queries.jsonl")
    baseline = read_jsonl(folder / "bm25.jsonl")
    base = index_by_id(baseline)
    if any(r["id"] in r["ranking"] for r in baseline):
        raise ValueError("Remove self-matches before scoring")
    prompts = validate_queries(queries)
    gains = routing.predict(model, prompts, baseline)
    utility = prefix_values(queries, baseline, read_jsonl(folder / "full.jsonl"))
    main = run(SEED, base, gains, utility, ledger=ledger, name=folder.name)
    sensitivity = []
    for seed in range(30):
        repeats = run(seed, base, gains, utility)
        sensitivity.append(
            {p: sum(y[p] for _, y, _ in repeats) / len(base) for p in ("transfer", "gap", "random")}
        )
    return dict(
        info=info,
        batches=len(main),
        ndcg={p: sum(y[p] for _, y, _ in main) / len(base) for p in POLICIES},
        pairs={p: sum(s[p] for _, _, s in main) for p in POLICIES},
        contrasts={ref: contrast(main, ref) for ref in ("fixed", "gap")},
        sensitivity=sensitivity,
        mean_sensitivity={p: fmean(r[p] for r in sensitivity) for p in sensitivity[0]},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = pooled(args.sources)
    print("Training rows", model["n_train"], flush=True)
    buf = io.StringIO()
    ledger = csv.writer(buf, lineterminator="\n")
    ledger.writerow(
        ["dataset", "row", "batch", *(p + t for p in POLICIES for t in ("_pairs", "_ndcg"))]
    )
    summary = dict(seed=SEED, width=WIDTH, rate=RATE, calibration=model["n_train"], datasets={})
    for name in TARGETS:
        stats = experiment(args.targets / name, model, ledger)
        print(name, {k: v for k, v in stats.items() if k != "sensitivity"}, flush=True)
        summary["datasets"][name] = stats
    write_text(args.out / "transfer.csv", buf.getvalue())
    write_text(args.out / "transfer.json", json.dumps(summary, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
