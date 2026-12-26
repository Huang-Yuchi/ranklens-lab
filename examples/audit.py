"""Catch a planted regression or compare BM25 with full reranking by dataset."""

import argparse
from pathlib import Path

from ranklens_lab import read_jsonl, write_jsonl
from ranklens_lab.audit import audit, summary
from ranklens_lab.data import identifier


def fixture():
    """Use intentionally planted changes. These are not production measurements."""
    queries, old, new = [], [], []
    for topic, count, losses, gains in [("payments", 30, 12, 1), ("catalog", 70, 4, 30)]:
        for i in range(count):
            key = f"{topic}-{i}"
            lang = "zh" if i % 2 else "en"
            query = f"订单 {key}" if lang == "zh" else f"Order {key}"
            right, wrong = f"{key}-help", f"{key}-other"
            queries.append(
                dict(id=key, query=query, qrels={right: 1, wrong: 0}, slices=[topic, lang])
            )
            good, bad = [right, wrong], [wrong, right]
            old.append(dict(id=key, ranking=bad if losses <= i < losses + gains else good))
            new.append(dict(id=key, ranking=bad if i < losses else good))
    return queries, old, new


def study(root):
    datasets = ["nfcorpus", "scifact", "fiqa"]
    queries, old, new = [], [], []
    for name in datasets:
        for part, rows in [("queries", queries), ("bm25", old), ("full", new)]:
            for row in read_jsonl(root / name / "test" / f"{part}.jsonl"):
                # Query IDs can recur across archives. Documents are scored within a query.
                row["id"] = name + "/" + identifier(row.get("id"))
                if part == "queries":
                    row["slices"] = [name]
                rows.append(row)
    return audit(queries, old, new, required=datasets, samples=2000, block_top1_regression=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, help="output root of prepare_study.py")
    args = parser.parse_args()
    if args.study_root:
        print(summary(study(args.study_root)))
        return
    out = Path("runs/audit-example")
    queries, old, new = fixture()
    write_jsonl(out / "queries.jsonl", queries)
    write_jsonl(out / "old.jsonl", old)
    write_jsonl(out / "new.jsonl", new)
    result = audit(queries, old, new, required=["payments"], block_top1_regression=True)
    print(summary(result))
    if result["slices"][0]["delta"] <= 0 or not any(
        reason.startswith("payments:") for reason in result["failures"]
    ):
        raise RuntimeError("Expected an overall gain and a failed payments check")
    print(f"Expected block reproduced. Synthetic inputs are in {out}.")


if __name__ == "__main__":
    main()
