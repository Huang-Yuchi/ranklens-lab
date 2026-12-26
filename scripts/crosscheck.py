"""Verify the two public ledgers with an independent TREC evaluator on private caches."""

import argparse
import csv
import json
import random
from importlib.metadata import version
from pathlib import Path

from ranklens_lab import read_jsonl
from ranklens_lab.data import index_by_id, write_text


def check(folder, ledger, *, transfer):
    import pytrec_eval

    labels = index_by_id(read_jsonl(folder / "queries.jsonl"))
    baseline = index_by_id(read_jsonl(folder / "bm25.jsonl"))
    full = index_by_id(read_jsonl(folder / "full.jsonl"))
    # The TREC implementation discounts integer grades linearly. Convert once
    # to match RankLens's declared exponential gain convention.
    qrels = {q: {d: 2**v - 1 for d, v in row["qrels"].items()} for q, row in labels.items()}
    if baseline.keys() != qrels.keys() or full.keys() != qrels.keys():
        raise ValueError("Cache IDs differ")
    ids = list(baseline)
    if transfer:
        ids.sort()
        random.Random(42).shuffle(ids)
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    labels_checked = 0
    biggest = 0
    for policy, records in ledger.items():
        if set(records) != set(range(len(ids))):
            raise ValueError(f"Incomplete ledger for {policy}")
        runs = {}
        for i, q in enumerate(ids):
            depth, _ = records[i]
            docs = baseline[q]["ranking"]
            values = (
                dict(zip(full[q]["ranking"], full[q].get("scores", []), strict=True))
                if depth
                else {}
            )
            if depth == 1 or not 0 <= depth <= len(docs) or (depth and values.keys() != set(docs)):
                raise ValueError(f"Invalid prefix for row {i}")
            # Independent reconstruction. Unique monotonically decreasing
            # scores encode the given rank order, including original ties.
            ordered = sorted(docs[:depth], key=values.__getitem__, reverse=True) + docs[depth:]
            runs[q] = {d: float(len(docs) - j) for j, d in enumerate(ordered)}
        results = evaluator.evaluate(runs)
        for i, q in enumerate(ids):
            error = abs(results[q]["ndcg_cut_10"] - records[i][1])
            if not error <= 1e-10:
                raise ValueError(f"External nDCG disagrees at {policy} row {i}")
            biggest = max(biggest, error)
            labels_checked += 1
    return {
        "queries": len(ids),
        "policies": len(ledger),
        "rows": labels_checked,
        "max_abs_error": biggest,
    }


def read_ledger(path, *, transfer):
    tables = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if transfer:
                fields = [
                    (key[:-6], key, key[:-6] + "_ndcg") for key in row if key.endswith("_pairs")
                ]
            else:
                fields = [(row["policy"], "pairs", "ndcg10")]
            for policy, cost, metric in fields:
                rows = tables.setdefault(row["dataset"], {}).setdefault(policy, {})
                i = int(row["row"])
                if i in rows:
                    raise ValueError(f"Duplicate row {i}")
                rows[i] = int(row[cost]), float(row[metric])
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--ledgers", type=Path, default=Path(__file__).resolve().parents[1] / "docs")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = {"pytrec-eval-terrier": version("pytrec-eval-terrier"), "datasets": {}}
    for transfer, filename, root in [
        (False, "paired.csv", args.sources),
        (True, "transfer.csv", args.targets),
    ]:
        tables = read_ledger(args.ledgers / filename, transfer=transfer)
        expected = {"arguana", "scidocs"} if transfer else {"nfcorpus", "fiqa", "scifact"}
        policies = {"bm25", "fixed", "gap", "random", "full"}
        policies.update({"transfer", "oracle"} if transfer else {"learned"})
        if tables.keys() != expected:
            raise ValueError("Unexpected or missing collection")
        for name, ledger in tables.items():
            if ledger.keys() != policies:
                raise ValueError(f"Unexpected or missing policy for {name}")
            folder = root / name if transfer else root / name / "test"
            row = check(folder, ledger, transfer=transfer)
            print(name, row, flush=True)
            report["datasets"][name] = row
    if sum(row["rows"] for row in report["datasets"].values()) != 24468:
        raise ValueError("Missing evaluations")
    write_text(args.output, json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
