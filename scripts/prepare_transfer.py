"""Build two untouched retrieval pools and cache pair logits without model tuning."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from prepare_study import WEIGHTS

from ranklens_lab import load_corpus, neural, read_jsonl, write_jsonl
from ranklens_lab.data import validate_queries, write_text
from ranklens_lab.retrieval import rerank, search

ARCHIVES = {
    "arguana": "cfdf79adce27a401b3cd3ea267903134dbfab2c6afeb95d7fe5724a00bf7557b",
    "scidocs": "96640201687767c9b1fcc5af7a80b90fb325b37fa25329c2586c25edcfa17ef1",
}


def remove_self(row):
    pairs = [(d, s) for d, s in zip(row["ranking"], row["scores"], strict=True) if d != row["id"]][
        :10
    ]
    return dict(id=row["id"], ranking=[d for d, _ in pairs], scores=[s for _, s in pairs])


def build(name, archive, folder):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Unexpected archive for {name}")
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Start with a fresh dataset directory")
    with ZipFile(archive) as z:

        def rows(part):
            with z.open(f"{name}/{part}.jsonl") as stream:
                for line in stream:
                    yield json.loads(line)

        docs = {
            r["_id"]: (r.get("title", "") + "\n" + r["text"]).strip() or "." for r in rows("corpus")
        }
        prompts = {r["_id"]: r["text"] for r in rows("queries")}
        labels = {}
        with z.open(f"{name}/qrels/test.tsv") as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf8"), delimiter="\t")
            next(reader)
            for q, doc, grade in reader:
                labels.setdefault(q, {})[doc] = int(grade)
    queries = [dict(id=q, query=prompts[q], qrels=rel) for q, rel in labels.items()]
    # Retain judgments missing from the official corpus in the ideal ranking.
    missing = sum(d not in docs for rel in labels.values() for d in rel)
    texts = validate_queries(queries)
    print(name, len(queries), "queries", len(docs), "docs. Indexing...", flush=True)
    raw = search(docs, texts, depth=11)
    base = [remove_self(row) for row in raw]
    info = dict(
        dataset=name,
        archive=ARCHIVES[name],
        queries=len(queries),
        docs=len(docs),
        missing=missing,
        self_removed=sum(row["id"] in row["ranking"] for row in raw),
    )
    write_jsonl(folder / "corpus.jsonl", (dict(id=k, text=v) for k, v in docs.items()))
    write_jsonl(folder / "queries.jsonl", queries)
    write_jsonl(folder / "bm25.jsonl", base)
    write_text(folder / "info.json", json.dumps(info, indent=2))
    print(info, flush=True)


def cache(folder, model, device):
    if hashlib.sha256((model / "model.safetensors").read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Use the pinned MiniLM checkpoint")
    if (folder / "full.jsonl").exists():
        raise ValueError("Refusing to replace an existing cache")
    scorer = neural.load_scorer(model, batch_size=10, max_length=256, device=device)
    docs = load_corpus(folder / "corpus.jsonl")
    queries = validate_queries(read_jsonl(folder / "queries.jsonl"))
    full = rerank(docs, queries, read_jsonl(folder / "bm25.jsonl"), scorer, depth=10)
    write_jsonl(folder / "full.jsonl", full)
    print(folder.name, sum(r["scored_pairs"] for r in full), "pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(ARCHIVES))
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    folder = args.out / args.dataset
    if args.score_only and not args.model:
        parser.error("--score-only requires --model")
    if not args.score_only:
        build(args.dataset, args.archives / (args.dataset + ".zip"), folder)
    if args.model:
        cache(folder, args.model, args.device)


if __name__ == "__main__":
    main()
