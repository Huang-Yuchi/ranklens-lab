"""Reproduce the public-data example from a local BEIR SciFact archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from ranklens_lab import compare, learning, mine, neural, write_jsonl
from ranklens_lab.data import validate_queries
from ranklens_lab.output import save, summary
from ranklens_lab.retrieval import rerank, search

SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


def dataset(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(
            "Unexpected archive. Use the BEIR SciFact release documented in docs/benchmark.md"
        )
    with ZipFile(path) as archive:

        def rows(name):
            return [json.loads(line) for line in archive.read(f"scifact/{name}.jsonl").splitlines()]

        corpus = {r["_id"]: (r["title"] + "\n" + r["text"]).strip() for r in rows("corpus")}
        questions = {r["_id"]: r["text"] for r in rows("queries")}
        splits = {}
        for name in ("train", "test"):
            judgments = {}
            stream = io.StringIO(archive.read(f"scifact/qrels/{name}.tsv").decode())
            for qid, doc, grade in list(csv.reader(stream, delimiter="\t"))[1:]:
                judgments.setdefault(qid, {})[doc] = int(grade)
            splits[name] = [dict(id=q, query=questions[q], qrels=v) for q, v in judgments.items()]
    if {q["id"] for q in splits["train"]} & {q["id"] for q in splits["test"]}:
        raise ValueError("split IDs overlap")
    return corpus, splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/scifact"))
    p.add_argument("--base-model", help="Optional BERT checkpoint directory or Hub ID")
    p.add_argument("--seed", type=int, default=42, help="Neural initialization and shuffle seed")
    p.add_argument("--distill", action="store_true", help="Also fit a teacher-guided linear model")
    args = p.parse_args()
    out = args.out
    if args.distill and not args.base_model:
        p.error("--distill requires --base-model")
    if out.exists() and any(out.iterdir()):
        p.error("use a new or empty output directory")
    corpus, splits = dataset(args.archive)
    train, test = splits["train"], splits["test"]
    train_text = validate_queries(train, corpus)
    test_text = validate_queries(test, corpus)
    print(f"{len(corpus)} documents, {len(train)} train, {len(test)} test", flush=True)
    write_jsonl(out / "corpus.jsonl", ({"id": key, "text": t} for key, t in corpus.items()))
    write_jsonl(out / "queries.jsonl", test)
    train_run = search(corpus, train_text, depth=10)
    pairs, _ = mine(train, corpus, train_run, limit=1, allow_unjudged=True)
    write_jsonl(out / "train-pairs.jsonl", pairs)
    base = search(corpus, test_text, depth=10)
    write_jsonl(out / "bm25.jsonl", base)
    print(learning.train(pairs, out / "linear.json"), flush=True)

    def evaluate(name, scorer, depth=10, margin=None):
        run = rerank(corpus, test_text, base, scorer, depth=depth, margin=margin)
        write_jsonl(out / (name + ".jsonl"), run)
        result = compare(test, base, run, k=10, corpus=corpus)
        save(result, out / name, corpus)
        print(name, summary(result), flush=True)
        top = compare(test, base, run, k=1, corpus=corpus)
        save(top, out / (name + "-top1"), corpus)
        print("Hit@1:", top["counts"], flush=True)

    evaluate("linear", learning.load_scorer(out / "linear.json"))
    if args.base_model:
        checkpoint = out / "checkpoint"
        print(
            neural.train(
                pairs,
                checkpoint,
                base_model=args.base_model,
                batch_size=4,
                max_length=128,
                epochs=1,
                seed=args.seed,
            ),
            flush=True,
        )
        teacher = neural.load_scorer(checkpoint, batch_size=10)
        evaluate("bert", teacher)
        evaluate("adaptive", teacher, depth=5, margin=5)
        if args.distill:
            print(learning.train(pairs, out / "distilled.json", teacher=teacher), flush=True)
            evaluate("distilled", learning.load_scorer(out / "distilled.json"))


if __name__ == "__main__":
    main()
