"""Compare serial and pooled admission under the same 16-client burst workload."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import random
from pathlib import Path
from statistics import fmean
from time import perf_counter

from ranklens_lab import load_corpus, neural, read_jsonl, routing
from ranklens_lab.data import index_by_id, read_json, validate_queries, write_text
from ranklens_lab.metrics import score
from ranklens_lab.streaming import AsyncRouter

BURST = 16
PACK = 10
RATE = 3
WAIT_MS = 5


async def trial(model, scorer, requests, width, pack):
    async def invoke(request):
        start = perf_counter()
        result = await service.rerank(*request)
        return result, (perf_counter() - start) * 1000

    results = []
    async with AsyncRouter(
        model, scorer, max_batch=width, pairs_per_query=RATE, pack_size=pack, max_wait_ms=WAIT_MS
    ) as service:
        start = perf_counter()
        for first in range(0, len(requests), BURST):
            group = requests[first : first + BURST]
            results.extend(await asyncio.gather(*(invoke(req) for req in group)))
        elapsed = perf_counter() - start
    counters = service.stats()
    if not (
        counters["completed"] == len(requests)
        and counters["attempted_pairs"] == counters["planned_pairs"]
        and counters["planned_pairs"] <= len(requests) * RATE
        and not counters["scoring_errors"]
    ):
        raise RuntimeError("incomplete trial or budget violation")
    latencies = sorted(ms for _, ms in results)
    record = dict(
        max_batch=width,
        pack=pack,
        seconds=round(elapsed, 6),
        queries_per_second=round(len(requests) / elapsed, 3),
        pairs_per_second=round(counters["attempted_pairs"] / elapsed, 3),
        latency_ms={
            f"p{p}": round(latencies[math.ceil(len(latencies) * p / 100) - 1], 3)
            for p in (50, 95, 99)
        },
        counts=counters,
    )
    return [row for row, _ in results], record


def inspect_trial(results, first, full, labels):
    plan = {r["id"]: res.planned_pairs for r, res in zip(first, results, strict=True)}
    expected = routing.replay(first, full, plan)
    changed = 0
    values = []
    for result, replay in zip(results, expected, strict=True):
        ranking = list(result.ranking)
        changed += ranking != replay["ranking"]
        metrics = score(labels[replay["id"]]["qrels"], ranking, 10)
        if metrics:
            values.append(metrics["ndcg"])
    return dict(changed_vs_replay=changed, judged=len(values), ndcg10=round(fmean(values), 7))


async def measure(folder, scorer, repeats):
    model = read_json(folder / "router.json")
    corpus = load_corpus(folder / "corpus.jsonl")
    queries, first, full = [
        read_jsonl(folder / "test" / f"{name}.jsonl") for name in ("queries", "bm25", "full")
    ]
    texts = validate_queries(queries, corpus)
    labels = index_by_id(queries)
    # Reject calibration IDs here. Live callers use transient IDs scoped to a batch.
    routing.predict(model, texts, first)
    inputs = {
        r["id"]: (
            texts[r["id"]],
            [(d, corpus[d], s) for d, s in zip(r["ranking"], r.get("scores", []), strict=True)],
        )
        for r in first
    }
    warmup = [(q, text) for q, docs in inputs.values() for _, text, _ in docs][: PACK * 3]
    scorer(warmup)
    records = []
    for i in range(repeats):
        seed = 42 + i
        order = first.copy()
        random.Random(seed).shuffle(order)
        requests = [inputs[r["id"]] for r in order]
        arms = [(1, None), (BURST, None), (BURST, PACK)]
        start = i % len(arms)
        pooled_plan = None
        for width, pack in arms[start:] + arms[:start]:
            results, record = await trial(model, scorer, requests, width, pack)
            if width == BURST:
                plan = [r.planned_pairs for r in results]
                if pooled_plan is not None and pooled_plan != plan:
                    raise RuntimeError("packing changed the plan")
                pooled_plan = plan
            record.update(inspect_trial(results, order, full, labels), seed=seed)
            print(json.dumps(record), flush=True)
            records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="one prepared study folder")
    parser.add_argument("--model", type=Path, required=True, help="same checkpoint as the study")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not args.model.is_dir():
        parser.error("--model must be a local checkpoint directory")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorer = neural.load_scorer(args.model, device=device, batch_size=PACK, max_length=256)
    records = asyncio.run(measure(args.dataset, scorer, args.repeats))
    report = dict(
        dataset=read_json(args.dataset / "info.json")["dataset"],
        python=platform.python_version(),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        burst=BURST,
        pairs_per_query=RATE,
        max_wait_ms=WAIT_MS,
        trials=records,
    )
    write_text(args.output, json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
