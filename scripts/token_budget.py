"""Replay fixed and learned policies under measured MiniLM input token costs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

from ranklens_lab import load_corpus, read_jsonl, routing, write_jsonl
from ranklens_lab.costs import plan_tokens
from ranklens_lab.data import index_by_id, texts, write_text
from ranklens_lab.metrics import score
from ranklens_lab.scalable import allocate_bounded

REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {
    "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
    "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
    "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
MAX_LENGTH = 256


def measure_lengths(tokenizer, queries, corpus, baseline):
    """Use the reranker's exact pair truncation, before adding batch padding."""
    lengths = {row["id"]: [] for row in baseline}
    pairs = [(row["id"], d) for row in baseline for d in row["ranking"]]
    for start in range(0, len(pairs), 256):
        batch = pairs[start : start + 256]
        features = tokenizer(
            [queries[q] for q, _ in batch],
            [corpus[d] for _, d in batch],
            padding=False,
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_LENGTH,
        )
        for (q, _), tokens in zip(batch, features["input_ids"], strict=True):
            if not 1 <= len(tokens) <= MAX_LENGTH:
                raise ValueError("unexpected tokenizer output length")
            lengths[q].append(len(tokens))
    return lengths


def lengths_file(path, baseline, lengths):
    write_jsonl(
        path,
        (
            dict(id=row["id"], ranking=row["ranking"], lengths=lengths[row["id"]])
            for row in baseline
        ),
    )


def spending(lengths, plan):
    return sum(sum(lengths[q][:d]) for q, d in plan.items())


def benchmark(folder, tokenizer, lengths_out):
    router = routing.fit_router(
        *(read_jsonl(folder / "dev" / f"{part}.jsonl") for part in ("queries", "bm25", "full"))
    )
    queries = read_jsonl(folder / "test/queries.jsonl")
    baseline = read_jsonl(folder / "test/bm25.jsonl")
    question_text = texts(queries, "query")
    forecasts = routing.predict(router, question_text, baseline)
    corpus = load_corpus(folder / "corpus.jsonl")
    lengths = measure_lengths(tokenizer, question_text, corpus, baseline)
    if lengths_out:
        lengths_file(lengths_out / (folder.name + ".jsonl"), baseline, lengths)

    fixed = {r["id"]: min(3, len(r["ranking"])) if len(r["ranking"]) >= 2 else 0 for r in baseline}
    cap = spending(lengths, fixed)
    pair_cap = len(baseline) * 3
    pairs = routing.allocate(forecasts, budget=pair_cap)
    # Short pools can make fixed top three spend less than 3*N. Isolate
    # that effect by also imposing the number of pairs it actually used.
    matched = routing.allocate(forecasts, budget=sum(fixed.values()))
    bounded = allocate_bounded(forecasts, budget=pair_cap)
    tokens = plan_tokens(forecasts, lengths, budget=cap)
    if spending(lengths, tokens.plan) != tokens.spent or tokens.spent > cap:
        raise ValueError("token accounting mismatch")

    # Read full test scores and apply judgments only after every plan is fixed.
    full = read_jsonl(folder / "test/full.jsonl")
    labels = index_by_id(queries)

    def replay(plan):
        run = routing.replay(baseline, full, plan)
        costs = spending(lengths, plan)
        return dict(
            pairs=sum(plan.values()),
            tokens=costs,
            over_budget=max(0, costs - cap),
            ndcg10=fmean(score(labels[r["id"]]["qrels"], r["ranking"], 10)["ndcg"] for r in run),
        )

    return dict(
        dataset=folder.name,
        queries=len(baseline),
        measured_pairs=sum(map(len, lengths.values())),
        token_cap=cap,
        pair_cap=pair_cap,
        pair_solver_changes=sum(pairs[q] != bounded.plan[q] for q in pairs),
        changed_depths=sum(pairs[q] != tokens.plan[q] for q in pairs),
        fixed=replay(fixed),
        pair_policy=replay(pairs),
        matched_pair_policy=replay(matched),
        token_policy=replay(tokens.plan),
        forecast_sum=tokens.gain,
        upper_bound=tokens.upper_bound,
        max_forecast_regret=tokens.gap,
    )


def main():
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lengths-out", type=Path, help="save per-query lengths and IDs locally")
    args = parser.parse_args()
    for name, digest in FILES.items():
        if hashlib.sha256((args.model / name).read_bytes()).hexdigest() != digest:
            parser.error(f"Unexpected {name} for MiniLM revision {REVISION}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(args.model), local_files_only=True, trust_remote_code=False
    )
    results = []
    for name in ("scifact", "nfcorpus", "fiqa"):
        row = benchmark(args.runs / name, tokenizer, args.lengths_out)
        print(name, row, flush=True)
        results.append(row)
    report = dict(
        revision=REVISION,
        max_length=MAX_LENGTH,
        tokenizer=type(tokenizer).__name__,
        transformers=transformers.__version__,
        results=results,
    )
    write_text(args.output, json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
