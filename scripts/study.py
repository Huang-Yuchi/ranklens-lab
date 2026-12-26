"""Build the public cost curves and a paired, text-free ledger from frozen scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path
from statistics import fmean

from ranklens_lab import read_jsonl, routing
from ranklens_lab.data import index_by_id, read_json, validate_queries, write_text
from ranklens_lab.metrics import score

NAMES = {"nfcorpus": "NFCorpus", "scifact": "SciFact", "fiqa": "FiQA"}
ANCHOR = 3
DRAWS = 2000
SEED = 42
PREFIX = "window.RANKLENS_STUDY = "


def load(folder):
    return tuple(read_jsonl(folder / (part + ".jsonl")) for part in ("queries", "bm25", "full"))


def interval(delta, draws=DRAWS):
    """Percentile paired bootstrap on a fixed plan (no replanning within a draw)."""
    if min(delta) == max(delta):
        return [delta[0]] * 2
    rng = random.Random(SEED)
    values = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(draws))
    return [values[draws // 40 - 1], values[draws * 39 // 40 - 1]]


def uniform(base, depth):
    return {row["id"]: n if (n := min(depth, len(row["ranking"]))) > 1 else 0 for row in base}


def priority(base, budget, *, by_gap):
    """Consider full prefixes in a fixed order, skipping ones too expensive to fit."""
    result = uniform(base, 0)
    available = [r for r in base if len(r["ranking"]) > 1]

    def key(row):
        if by_gap:
            return row["scores"][0] - row["scores"][1], row["id"]
        return hashlib.sha256(f"{SEED}:{row['id']}".encode()).digest()

    for row in sorted(available, key=key):
        n = len(row["ranking"])
        if n <= budget:
            result[row["id"]] = n
            budget -= n
    return result


def plans(base, predictions):
    yield "bm25", 0, uniform(base, 0)
    yield "full", 10 * len(base), uniform(base, 10)
    for cap in range(11):
        total = len(base) * cap
        yield "fixed", total, uniform(base, cap)
        yield "random", total, priority(base, total, by_gap=False)
        yield "gap", total, priority(base, total, by_gap=True)
        yield "learned", total, routing.allocate(predictions, budget=total)


def evaluate(labels, run):
    outcomes = []
    for row in run:
        rel = labels[row["id"]]["qrels"]
        result = score(rel, row["ranking"], 10)
        first = int(bool(row["ranking"]) and rel.get(row["ranking"][0], 0) > 0)
        outcomes.append((result["ndcg"], first, result["mrr"]))
    return outcomes


def difference(a, b):
    return [x[0] - y[0] for x, y in zip(a, b, strict=True)]


def summarize(policy, total, allocation, outcomes, control):
    costs = list(allocation.values())
    if sum(costs) > total:
        raise ValueError("pair cap exceeded")
    flips = Counter(x[1] - y[1] for x, y in zip(outcomes, control, strict=True))
    ndcg, hit1, mrr = (fmean(col) for col in zip(*outcomes, strict=True))
    return dict(
        policy=policy,
        budget=total,
        pairs=sum(costs),
        ndcg=ndcg,
        hit1=hit1,
        mrr=mrr,
        gained=flips[1],
        lost=flips[-1],
        ci=interval(difference(outcomes, control)),
        depths=dict(sorted(Counter(costs).items())),
    )


def benchmark(folder, ledger):
    meta = read_json(folder / "info.json")
    name = meta["dataset"]
    model = routing.fit_router(*load(folder / "dev"), depths=[2, 5, 10], k=10, alpha=20.0)
    write_text(folder / "router.json", json.dumps(model, allow_nan=False))
    queries, base, full = load(folder / "test")
    # Test qrels are used only by evaluate, never as features or for plan selection.
    texts = validate_queries(queries)
    predictions = routing.predict(model, texts, base)
    labels = index_by_id(queries)
    control = evaluate(labels, base)
    points, primary = [], {}
    for policy, total, allocation in plans(base, predictions):
        candidate = routing.replay(base, full, allocation)
        outcomes = evaluate(labels, candidate)
        point = summarize(policy, total, allocation, outcomes, control)
        points.append(point)
        if policy in ("bm25", "full") or total == len(queries) * ANCHOR:
            primary[policy] = outcomes
            for i, (r, outcome) in enumerate(zip(candidate, outcomes, strict=True)):
                ledger.writerow([name, i, policy, r["scored_pairs"], *outcome])
            print(
                name,
                policy,
                point["pairs"],
                round(point["ndcg"], 5),
                round(point["hit1"], 5),
                point["gained"],
                point["lost"],
                point["depths"],
                flush=True,
            )
    contrasts = {}
    for key, reference in primary.items():
        if key == "learned":
            continue
        delta = difference(primary["learned"], reference)
        contrasts[key] = dict(delta=fmean(delta), ci=interval(delta))
    print(name, "learned minus controls", contrasts, flush=True)
    return dict(
        id=name,
        name=NAMES[name],
        model="MS MARCO MiniLM-L6",
        dev=meta["dev"],
        trainable=model["n_train"],
        test=len(base),
        docs=meta["docs"],
        removed=meta["removed"],
        points=points,
        contrasts=contrasts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    buf = io.StringIO()
    ledger = csv.writer(buf, lineterminator="\n")
    ledger.writerow(["dataset", "row", "policy", "pairs", "ndcg10", "hit1", "mrr10"])
    study = dict(
        anchor=ANCHOR,
        samples=DRAWS,
        seed=SEED,
        datasets=[benchmark(args.runs / name, ledger) for name in NAMES],
    )
    payload = json.dumps(study, separators=(",", ":"), allow_nan=False)
    write_text(args.out / "lab-data.js", PREFIX + payload + ";\n")
    write_text(args.out / "paired.csv", buf.getvalue())


if __name__ == "__main__":
    main()
