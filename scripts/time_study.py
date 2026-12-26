"""Time real inference from in-memory pools. Rotate paired trials and verify replay."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from study import ANCHOR, NAMES, load, uniform

from ranklens_lab import load_corpus, neural, routing
from ranklens_lab.data import read_json, validate_queries, write_text


def measure(folder, scorer, sync, size):
    router = read_json(folder / "router.json")
    corpus = load_corpus(folder / "corpus.jsonl")
    questions, first, full = load(folder / "test")
    queries = validate_queries(questions)
    cases = ("full", "fixed", "learned")
    report = {key: {"seconds": [], "planning_ms": []} for key in cases}
    warmup = [(queries[r["id"]], corpus[d]) for r in first[:40] for d in r["ranking"]]
    scorer(warmup[: size * 3])
    for i in range(len(cases)):
        for key in cases[i:] + cases[:i]:
            sync()
            start = perf_counter()
            if key == "learned":
                plan = routing.plan(router, queries, first, budget=len(first) * ANCHOR)
            else:
                plan = uniform(first, 10 if key == "full" else ANCHOR)
            middle = perf_counter()
            result = routing.execute(corpus, queries, first, scorer, plan, pack_size=size)
            sync()
            stop = perf_counter()
            simulated = routing.replay(first, full, plan)
            record = report[key]
            record["seconds"].append(round(stop - start, 6))
            record["planning_ms"].append(round((middle - start) * 1000, 3))
            record["pairs"] = sum(r["scored_pairs"] for r in result)
            changed = sum(
                a["ranking"] != b["ranking"] for a, b in zip(result, simulated, strict=True)
            )
            record["max_changed_rankings"] = max(record.get("max_changed_rankings", 0), changed)
            record["median_seconds"] = median(record["seconds"])
            print(folder.name, key, record, flush=True)
    return report


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorer = neural.load_scorer(
        args.model, device=device, batch_size=args.batch_size, max_length=256
    )
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    result = dict(
        torch=str(torch.__version__),
        batch_size=args.batch_size,
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        datasets={},
    )
    for name in NAMES:
        result["datasets"][name] = measure(args.runs / name, scorer, sync, args.batch_size)
        write_text(args.output, json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
