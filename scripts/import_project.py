"""Convert existing local retrieval studies without importing or executing their code."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def _records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path.name}:{i}: expected a JSON object")
                yield row


def _quora_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for row in reader:
            q, d = (row[k].strip().lower() for k in ("sentence1", "sentence2"))
            if q and d:
                yield q, d, float(row["is_duplicate"]) == 1


def _doc_numbers(row, field, count):
    ids = row[field]
    if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < count for i in ids):
        raise ValueError(f"invalid {field} document IDs")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate {field} document IDs")
    return [str(i) for i in ids]


def quora(project):
    """Rebuild IDs in dev-file order, keeping training labels separate."""
    numbers = {}
    gold = defaultdict(set)
    for q, d, pos in _quora_rows(project / "data/quora-dev.csv"):
        if re.search(r"[\u3400-\u9fff]", q + d):
            continue
        doc = numbers.setdefault(d, str(len(numbers)))
        if pos and q != d:
            gold[q].add(doc)
    queries, before, after, hints = [], [], [], []
    query_ids = {}
    for i, row in enumerate(_records(project / "results/upgrade/ranking/quora.jsonl"), 1):
        query, qid = row["query"], f"q{i}"
        n = len(numbers)
        if row["corpus_size"] != n:
            raise ValueError(f"{qid}: corpus size differs from saved run")
        labels = _doc_numbers(row, "gold", n)
        if not labels or set(labels) != gold[query] or query in query_ids:
            raise ValueError(f"{qid}: repeated query or mismatched dev labels")
        a, b = (_doc_numbers(row, field, n) for field in ("original", "after"))
        if set(a) != set(b):
            raise ValueError(f"{qid}: changed candidate pool")
        query_ids[query] = qid
        queries.append({"id": qid, "query": query, "qrels": dict.fromkeys(labels, 1)})
        before.append({"id": qid, "ranking": a})
        after.append({"id": qid, "ranking": b})

    # Duplicacy is symmetric. Both directions matter when auditing omitted positives.
    seen = set()
    for left, right, pos in _quora_rows(project / "data/quora-train.csv"):
        if pos:
            for q, d in ((left, right), (right, left)):
                if q in query_ids and d in numbers and numbers[d] not in gold[q]:
                    seen.add((query_ids[q], numbers[d]))
    hints.extend({"id": qid, "doc_id": doc} for qid, doc in sorted(seen))
    corpus = [{"id": doc, "text": text} for text, doc in numbers.items()]
    return queries, corpus, before, after, hints


def labpilot(project):
    """Compare BGE and RRF using document IDs and original-language Markdown."""
    docs = {}
    folder = project / "data/knowledge"
    for path in sorted(folder.glob("*.md")):
        if path.resolve().parent != folder.resolve():
            raise ValueError(f"external Markdown link: {path.name}")
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        ids = [s.partition(":")[2].strip() for s in lines[:20] if s.startswith("Doc-ID:")]
        if len(ids) != 1 or not ids[0] or ids[0] in docs:
            raise ValueError(f"missing or duplicate Doc-ID in {path.name}")
        body = "\n".join(
            s for i, s in enumerate(lines) if i >= 20 or not s.startswith(("Doc-ID:", "Source:"))
        ).strip()
        if not body:
            raise ValueError(f"empty document in {path.name}")
        docs[ids[0]] = body

    runs = {"bge": {}, "rrf": {}}
    expected = {}
    for row in _records(project / "artifacts/algorithms/dev_bge/retrieval.jsonl"):
        method = row["method"]
        if method not in runs:
            continue
        q, label, ids = row["query"], row["expected"], row["top5"]
        if not isinstance(q, str) or not q.strip() or not isinstance(ids, list):
            raise ValueError("expected nonempty query and top5 array")
        if label not in docs or not set(ids).issubset(docs):
            raise ValueError("unknown document ID in run")
        ranked = list(dict.fromkeys(ids))
        if expected.setdefault(q, label) != label or runs[method].setdefault(q, ranked) != ranked:
            raise ValueError("inconsistent repeated query")
    if runs["bge"].keys() != runs["rrf"].keys():
        raise ValueError("BGE and RRF must cover identical queries")
    queries, before, after = [], [], []
    for i, q in enumerate(runs["bge"], 1):
        qid = f"q{i}"
        queries.append({"id": qid, "query": q, "qrels": {expected[q]: 1}})
        before.append({"id": qid, "ranking": runs["bge"][q]})
        after.append({"id": qid, "ranking": runs["rrf"][q]})
    corpus = [{"id": k, "text": v} for k, v in docs.items()]
    return queries, corpus, before, after, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["quora", "labpilot"])
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            raise ValueError("choose an empty or new output directory")
        converter = quora if args.source == "quora" else labpilot
        records = converter(args.project)
        if not records[0]:
            raise ValueError("no comparable queries")
        args.out.mkdir(parents=True, exist_ok=True)
        names = ("queries", "corpus", "baseline", "candidate", "hints")
        for name, rows in zip(names, records, strict=True):
            with (args.out / f"{name}.jsonl").open("x", encoding="utf8", newline="\n") as out:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=out)
        print(f"{len(records[0])} queries, {len(records[1])} documents, {len(records[4])} hints")
    except (ValueError, OSError, TypeError, KeyError, csv.Error, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
