"""Calibration-only Greedy-k and masked Choppy adaptations on short BM25 lists.

The first stage and cached outcomes match scripts/transfer.py. Each neural seed
sees only the calibration set. All choices are frozen before reading test logits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
from pathlib import Path
from statistics import fmean, stdev

from ranklens_lab import read_jsonl, routing
from ranklens_lab.data import index_by_id, validate_queries, write_text

if __package__:
    from . import controlled, transfer
else:
    import controlled
    import transfer

DEPTHS = (0, 2, 3, 5, 10)
SEEDS = controlled.SEEDS
EPOCHS = 40
WIDTH, RATE = 30, 3


def available(row):
    """Skip plus distinct clipped endpoints. Unused ranks are still encoder inputs."""
    return sorted({transfer.cost(row, d) for d in DEPTHS})


def greedy_k(base, values, cap):
    """Training-optimal fixed cutoff among eligible nominal depths. Prefer shorter ties."""
    return max(
        (d for d in DEPTHS if d <= cap),
        key=lambda d: math.fsum(values[r["id"]][transfer.cost(r, d)] for r in base),
    )


def masks(rows, mean, std):
    import torch

    scores = torch.zeros(len(rows), 11)
    padding = torch.ones_like(scores, dtype=torch.bool)
    valid = torch.zeros_like(padding)
    for i, row in enumerate(rows):
        n = len(row["ranking"])
        if n > 10:
            raise ValueError("expected top ten at most")
        if n >= 2:
            scores[i, 1 : n + 1] = (torch.tensor(row["scores"], dtype=torch.float32) - mean) / std
        padding[i, : n + 1] = False
        valid[i, available(row)] = True
    return scores, padding, valid


def network():
    import torch
    from torch import nn

    class Cutoff(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos = nn.Parameter(torch.randn(11, 15) * 0.1)
            self.encoder = nn.TransformerEncoderLayer(
                16, 2, dim_feedforward=32, dropout=0.0, batch_first=True
            )
            self.head = nn.Linear(16, 1, bias=False)

        def forward(self, scores, padding, valid):
            x = torch.cat((scores.unsqueeze(-1), self.pos.expand(len(scores), -1, -1)), dim=-1)
            hidden = self.encoder(x, src_key_padding_mask=padding)
            logits = self.head(hidden).squeeze(-1)
            return logits.masked_fill(~valid, -torch.inf).softmax(-1)

    return Cutoff()


def calibrate(root, names):
    import torch

    queries, rows, full = [], [], []
    for name in names:
        for table, part in zip((queries, rows, full), ("queries", "bm25", "full"), strict=True):
            for row in read_jsonl(root / name / "dev" / f"{part}.jsonl"):
                if len(names) > 1:
                    row["id"] = name + "/" + row["id"]
                table.append(row)
    ridge = routing.fit_router(queries, rows, full, k=10, depths=DEPTHS[1:], alpha=20.0)
    values = transfer.prefix_values(queries, rows, full)
    train = [r for r in rows if len(r["ranking"]) >= 2]
    if len(train) != ridge["n_train"]:
        raise ValueError("inconsistent training population")
    scores = [v for r in train for v in r["scores"]]
    mean = fmean(scores)
    std = stdev(scores) or 1.0
    x = masks(train, mean, std)
    targets = torch.zeros_like(x[0])
    for i, r in enumerate(train):
        ys = values[r["id"]]
        for d in available(r):
            targets[i, d] = ys[d] - ys[0]
    models = []
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = network()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
            for _ in range(EPOCHS):
                optimizer.zero_grad()
                loss = -(model(*x) * targets).sum(dim=-1).mean()
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite expected gain")
                loss.backward()
                optimizer.step()
            models.append(model.eval())
    return dict(
        ridge=ridge,
        models=models,
        normalization=(mean, std),
        greedy=greedy_k(train, values, RATE),
        free=greedy_k(train, values, 10),
    )


def plan(models, queries, rows):
    import torch

    base = index_by_id(rows)
    # Also enforce normalized text and query ID separation for all comparators.
    gains = routing.predict(models["ridge"], validate_queries(queries), rows)
    x = masks(rows, *models["normalization"])
    with torch.no_grad():
        predictions = [m(*x).tolist() for m in models["models"]]
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    ids = sorted(base)
    random.Random(42).shuffle(ids)
    queues = []
    for start in range(0, len(ids), WIDTH):
        batch = ids[start : start + WIDTH]
        cap = RATE * len(batch)
        plans = {
            "fixed3": {q: transfer.cost(base[q], 3) for q in batch},
            "greedy": {q: transfer.cost(base[q], models["greedy"]) for q in batch},
            "free_greedy": {q: transfer.cost(base[q], models["free"]) for q in batch},
            "ridge": routing.allocate({q: gains[q] for q in batch}, budget=cap),
        }
        for seed, pred in zip(SEEDS, predictions, strict=True):
            # Maximize the sum of selected probabilities. This is a projection,
            # not calibrated predicted nDCG. Each query's p(skip) is a constant.
            scores = {}
            for q in batch:
                p = pred[by_id[q]]
                scores[q] = {d: p[d] - p[0] for d in available(base[q])}
            plans[f"free_choppy{seed}"] = {q: max(scores[q], key=scores[q].get) for q in batch}
            plans[f"choppy{seed}"] = routing.allocate(scores, budget=cap)
        if any(sum(v.values()) > cap for k, v in plans.items() if not k.startswith("free_")):
            raise ValueError("batch cap violated")
        queues.append((batch, plans))
    return queues


def compare(name, folder, models, writer, first):
    queries = read_jsonl(folder / "queries.jsonl")
    rows = read_jsonl(folder / "bm25.jsonl")
    if name in transfer.TARGETS and any(r["id"] in r["ranking"] for r in rows):
        raise ValueError("self-match")
    queues = plan(models, queries, rows)
    base = index_by_id(rows)
    values = transfer.prefix_values(queries, rows, read_jsonl(folder / "full.jsonl"))
    keys = list(queues[0][1])
    if first:
        writer.writerow(["dataset", "batch", "row", "pool", *(f"y{d}" for d in DEPTHS), *keys])
    scores = {k: [] for k in keys}
    pairs = dict.fromkeys(keys, 0)
    for j, (batch, plans) in enumerate(queues):
        for i, q in enumerate(batch):
            writer.writerow(
                [
                    name,
                    j,
                    j * WIDTH + i,
                    len(base[q]["ranking"]),
                    *(values[q][transfer.cost(base[q], d)] for d in DEPTHS),
                    *(plans[k][q] for k in keys),
                ]
            )
        for k in keys:
            scores[k].append(math.fsum(values[q][plans[k][q]] for q in batch))
            pairs[k] += sum(plans[k].values())
    summary = {k: dict(ndcg=math.fsum(scores[k]) / len(base), pairs=pairs[k]) for k in keys}
    for key in ("choppy", "free_choppy"):
        runs = [f"{key}{s}" for s in SEEDS]
        scores[key] = [fmean(x) for x in zip(*(scores[k] for k in runs), strict=True)]
        v = [summary[k]["ndcg"] for k in runs]
        summary[key] = dict(ndcg=fmean(v), seed_sd=stdev(v), pairs=fmean(pairs[k] for k in runs))
    contrasts = {
        "ridge-" + ref: controlled.paired(
            [
                (len(batch), scores["ridge"][j] - scores[ref][j])
                for j, (batch, _) in enumerate(queues)
            ]
        )
        for ref in ("greedy", "choppy")
    }
    return dict(
        n=len(rows),
        n_train=models["ridge"]["n_train"],
        batches=len(queues),
        greedy_k=models["greedy"],
        free_k=models["free"],
        policies=summary,
        contrasts=contrasts,
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sources", "targets", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    results = {}
    for names in [(n,) for n in transfer.SOURCES] + [transfer.SOURCES]:
        models = calibrate(args.sources, names)
        for name in names if len(names) == 1 else transfer.TARGETS:
            folder = args.sources / name / "test" if len(names) == 1 else args.targets / name
            result = compare(name, folder, models, writer, not results)
            results[name] = result
            print(
                name, {k: result["policies"][k] for k in ["ridge", "greedy", "choppy"]}, flush=True
            )
    controlled.adjust(results)
    summary = dict(
        seeds=SEEDS,
        epochs=EPOCHS,
        rate=RATE,
        batch=WIDTH,
        depths=DEPTHS,
        shuffle=42,
        bootstrap_draws=controlled.DRAWS,
        torch=str(torch.__version__),
        ledger_sha256=hashlib.sha256(buf.getvalue().encode()).hexdigest(),
        datasets=results,
    )
    write_text(args.out / "cutoff.csv", buf.getvalue())
    write_text(args.out / "cutoff.json", json.dumps(summary, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
