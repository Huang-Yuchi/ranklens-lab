"""Convert TREC judgments and two ranked runs to aligned RankLens Lab JSONL files."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def lines(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                yield f"{path}:{number}", line.rstrip("\r\n")


def judgments(path: Path) -> dict[str, dict[str, int]]:
    result = {}
    for at, line in lines(path):
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"{at}: expected qid iteration doc_id grade")
        qid, _, doc, grade = fields
        if grade not in ("0", "1", "2", "3"):
            raise ValueError(f"{at}: expected grade 0..3")
        labels = result.setdefault(qid, {})
        if doc in labels:
            raise ValueError(f"{at}: duplicate judgment for {qid}/{doc}")
        labels[doc] = int(grade)
    if not result:
        raise ValueError(f"{path}: no judgments")
    return result


def query_texts(path: Path, labels: dict) -> dict[str, str]:
    result = {}
    for at, line in lines(path):
        qid, sep, text = line.partition("\t")
        if not sep or not qid or any(c.isspace() for c in qid) or not text.strip():
            raise ValueError(f"{at}: expected qid, a tab, and query text")
        if qid in result:
            raise ValueError(f"{at}: duplicate query ID {qid}")
        result[qid] = text
    if missing := labels.keys() - result.keys():
        raise ValueError(f"{path}: missing query text for {min(missing)}")
    return result


def rankings(path: Path, labels: dict) -> dict[str, list[str]]:
    ranked = {}
    seen = set()
    tag = None
    for at, line in lines(path):
        fields = line.split()
        if len(fields) != 6:
            raise ValueError(f"{at}: expected qid Q0 doc_id rank score run_tag")
        qid, _, doc, rank, score, run_tag = fields
        if tag is not None and tag != run_tag:
            raise ValueError(f"{at}: multiple run tags in one file")
        tag = run_tag
        if qid not in labels:
            raise ValueError(f"{at}: unknown query ID {qid}")
        try:
            position = int(rank)
            finite = math.isfinite(float(score))
        except ValueError as exc:
            raise ValueError(f"{at}: malformed rank or score") from exc
        if not rank.isascii() or not rank.isdigit() or position < 1 or not finite:
            raise ValueError(f"{at}: expected positive rank and finite score")
        positions = ranked.setdefault(qid, {})
        if position in positions:
            raise ValueError(f"{at}: duplicate rank {position} for {qid}")
        if (qid, doc) in seen:
            raise ValueError(f"{at}: duplicate document {doc} for {qid}")
        seen.add((qid, doc))
        positions[position] = doc
    result = {}
    for qid, positions in ranked.items():
        if max(positions) != len(positions):
            raise ValueError(f"{path}: ranks for {qid} must start at 1 without gaps")
        result[qid] = [positions[i] for i in range(1, len(positions) + 1)]
    return result


def convert(args):
    labels = judgments(args.qrels)
    texts = query_texts(args.queries, labels) if args.queries else {}
    runs = {
        "baseline": rankings(args.baseline, labels),
        "candidate": rankings(args.candidate, labels),
    }
    counts = {name: len(labels) - len(run) for name, run in runs.items()}
    summary = ", ".join(f"{name}={n}" for name, n in counts.items())
    if any(counts.values()) and not args.allow_missing:
        raise ValueError(
            f"missing queries ({summary}). Use --allow-missing to insert empty rankings"
        )

    # Validate every source before creating the output. Never replace an existing directory.
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "queries.jsonl").open("x", encoding="utf-8") as out:
        for qid, qrels in labels.items():
            row = {"id": qid, "query": texts.get(qid, qid), "qrels": qrels}
            print(json.dumps(row, ensure_ascii=False), file=out)
    for name, run in runs.items():
        with (args.out / f"{name}.jsonl").open("x", encoding="utf-8") as out:
            for qid in labels:
                row = {"id": qid, "ranking": run.get(qid, [])}
                print(json.dumps(row, ensure_ascii=False), file=out)
    print(f"{len(labels)} queries. Empty rankings inserted: {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qrels", required=True, type=Path, help="four-column TREC judgments")
    parser.add_argument("--baseline", required=True, type=Path, help="six-column baseline run")
    parser.add_argument("--candidate", required=True, type=Path, help="six-column candidate run")
    parser.add_argument("--queries", type=Path, help="optional headerless ID and text TSV")
    parser.add_argument("--allow-missing", action="store_true", help="fill absent queries with []")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    try:
        convert(parser.parse_args())
    except (OSError, ValueError) as error:
        print(f"import_trec: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
