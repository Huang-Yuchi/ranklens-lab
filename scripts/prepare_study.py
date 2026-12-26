"""Prepare fixed BM25 pools and a full cross-encoder score cache, one dataset at a time."""

import argparse
import csv
import hashlib
import io
import json
import unicodedata
from pathlib import Path
from zipfile import ZipFile

from ranklens_lab import load_corpus, neural, read_jsonl, write_jsonl
from ranklens_lab.data import validate_queries, write_text
from ranklens_lab.retrieval import rerank, search

ARCHIVES = {
    "fiqa": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
}
WEIGHTS = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def disjoint(dev, test):
    """Keep the official test intact. Discard matching calibration IDs or normalized texts."""
    ids = {q["id"] for q in test}
    normalized = {normalize(q["query"]) for q in test}
    return [q for q in dev if q["id"] not in ids and normalize(q["query"]) not in normalized]


def prepare(name, archive, out):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Unexpected {name} archive digest")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Use a new output directory for {name}")
    split = "train" if name == "scifact" else "dev"
    with ZipFile(archive) as z:

        def rows(part):
            return map(json.loads, z.read(f"{name}/{part}.jsonl").splitlines())

        corpus = {r["_id"]: (r.get("title", "") + "\n" + r["text"]).strip() for r in rows("corpus")}
        questions = {r["_id"]: r["text"] for r in rows("queries")}

        def labeled(part):
            labels = {}
            tsv = io.StringIO(z.read(f"{name}/qrels/{part}.tsv").decode("utf-8"))
            reader = csv.reader(tsv, delimiter="\t")
            next(reader)
            for q, doc, grade in reader:
                labels.setdefault(q, {})[doc] = int(grade)
            return [dict(id=q, query=questions[q], qrels=rel) for q, rel in labels.items()]

        original, test = labeled(split), labeled("test")
    # FiQA contains blank records, including judged ones. Keep all document IDs
    # and labels. A punctuation-only placeholder yields no BM25 postings.
    empty = sum(not text for text in corpus.values())
    corpus = {key: text or "." for key, text in corpus.items()}
    dev = disjoint(original, test)
    queries = validate_queries(dev + test, corpus)
    print(name, len(corpus), len(dev), len(test), "indexing", flush=True)
    # One inverted index, but no sharing of query judgments between splits.
    ranked = search(corpus, queries, depth=10)
    runs = {r["id"]: r for r in ranked}
    write_jsonl(out / "corpus.jsonl", ({"id": k, "text": v} for k, v in corpus.items()))
    for key, items in [("dev", dev), ("test", test)]:
        write_jsonl(out / key / "queries.jsonl", items)
        write_jsonl(out / key / "bm25.jsonl", [runs[q["id"]] for q in items])
    meta = dict(
        dataset=name,
        split=split,
        removed=len(original) - len(dev),
        docs=len(corpus),
        test=len(test),
        dev=len(dev),
        empty=empty,
        archive=ARCHIVES[name],
    )
    write_text(out / "info.json", json.dumps(meta, indent=2))
    print(meta, flush=True)


def cache(out, model, device):
    if hashlib.sha256((model / "model.safetensors").read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Expected MS MARCO MiniLM-L6-v2 weights, see docs/study.md")
    corpus = load_corpus(out / "corpus.jsonl")
    scorer = neural.load_scorer(model, batch_size=10, max_length=256, device=device)
    for part in ("dev", "test"):
        folder = out / part
        if (folder / "full.jsonl").exists():
            raise ValueError("Full score cache exists. Use a fresh directory.")
        queries = validate_queries(read_jsonl(folder / "queries.jsonl"), corpus)
        baseline = read_jsonl(folder / "bm25.jsonl")
        full = rerank(corpus, queries, baseline, scorer, depth=10)
        write_jsonl(folder / "full.jsonl", full)
        print(out.name, part, sum(r["scored_pairs"] for r in full), "pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(ARCHIVES))
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    folder = args.out / args.dataset
    if args.score_only and not args.model:
        parser.error("--score-only requires --model")
    if not args.score_only:
        prepare(args.dataset, args.archives / (args.dataset + ".zip"), folder)
    if args.model:
        cache(folder, args.model, args.device)


if __name__ == "__main__":
    main()
