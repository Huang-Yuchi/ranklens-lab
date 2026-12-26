"""Keep span-level judgments tied to immutable source text across chunking runs."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .data import (
    identifier,
    index_by_id,
    read_jsonl,
    texts,
    validate_grade,
    validate_queries,
    validate_runs,
    write_jsonl,
)


def _span(span, documents, digests, qid):
    if not isinstance(span, dict):
        raise ValueError(f"{qid}: expected a span object")
    source = identifier(span.get("source_id"), "source_id")
    if source not in documents:
        raise ValueError(f"{qid}: unknown source {source!r}")
    if "source_sha256" in span and span["source_sha256"] != digests[source]:
        raise ValueError(f"{qid}: source digest mismatch for {source!r}")
    start, end = span.get("start"), span.get("end")
    text = documents[source]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        raise ValueError(f"{qid}: invalid offsets in {source!r}")
    if text[start:end] != span.get("text") or not text[start:end].strip():
        raise ValueError(f"{qid}: span text mismatch or blank at {source!r}[{start}:{end}]")
    grade = span.get("grade", 1)
    validate_grade(grade)
    if grade == 0:
        raise ValueError(f"{qid}: evidence must be positive")
    return source, start, end, grade


def build_chunks(
    sources: list[dict],
    evidence: list[dict],
    *,
    size: int = 500,
    overlap: int = 80,
) -> tuple[list[dict], list[dict]]:
    """Split text by code point and attach every fully covering chunk to each span.

    Offsets are zero-based and ends are exclusive. Uncovered spans fail the
    run so a different chunk size cannot silently change the query set.
    """
    if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Expected integer sizes with 0 <= overlap < size")
    documents = texts(sources, "text")
    texts(evidence, "query")
    stride = size - overlap
    corpus, queries = [], []
    digests, chunks = {}, {}
    for source, text in documents.items():
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        digests[source] = digest
        for start in range(0, len(text), stride):
            end = min(start + size, len(text))
            window = text[start:end]
            if window.strip():
                doc = f"{source}#{start}-{end}"
                chunks[source, start] = doc
                corpus.append(
                    dict(
                        id=doc,
                        text=window,
                        source_id=source,
                        start=start,
                        end=end,
                        source_sha256=digest,
                    )
                )
            if end == len(text):
                break

    for row in evidence:
        qid = row["id"]
        if not isinstance(row.get("evidence"), list):
            raise ValueError(f"{qid}: supply an evidence list, or [] for no answer")
        seen, groups, qrels = set(), [], {}
        for span in row["evidence"]:
            source, start, end, grade = _span(span, documents, digests, qid)
            key = (source, start, end)
            if key in seen:
                raise ValueError(f"{qid}: duplicate evidence span {key}")
            seen.add(key)
            # A covering window starts in [end - size, start], at a stride boundary.
            first = max(0, (end - size + stride - 1) // stride * stride)
            group = [
                chunks[source, pos]
                for pos in range(first, start + 1, stride)
                if (source, pos) in chunks
            ]
            if not group:
                raise ValueError(f"{qid}: no chunk covers {key}. Increase size or overlap.")
            groups.append(group)
            for doc in group:
                qrels[doc] = max(qrels.get(doc, 0), grade)
        queries.append(dict(id=qid, query=row["query"], qrels=qrels, evidence_groups=groups))
    return corpus, queries


def span_coverage(
    corpus: list[dict],
    queries: list[dict],
    runs: list[dict],
    *,
    k: int,
    budget: int | None = None,
) -> dict[str, float]:
    """Fraction of evidence spans hit per answerable query from build_chunks.

    Count each annotated span once. Charge full returned text length, including
    overlapping text. Stop before the first chunk that exceeds the budget.
    """
    if (
        type(k) is not int
        or k < 1
        or (budget is not None and (type(budget) is not int or budget < 1))
    ):
        raise ValueError("k and optional budget must be positive integers")
    documents = texts(corpus, "text")
    prompts = validate_queries(queries, corpus=documents)
    validate_runs(runs, queries=prompts, corpus=documents)
    by_id = index_by_id(runs)
    result = {}
    for row in queries:
        qid = row["id"]
        groups = row.get("evidence_groups")
        if not isinstance(groups, list) or any(
            not isinstance(g, list) or not g or any(not isinstance(x, str) for x in g)
            for g in groups
        ):
            raise ValueError(f"{qid}: expected evidence_groups from build_chunks")
        if {doc for g in groups for doc in g} != {d for d, v in row["qrels"].items() if v > 0}:
            raise ValueError(f"{qid}: inconsistent evidence_groups and qrels")
        if not groups:
            continue
        retrieved, used = set(), 0
        for doc in by_id[qid]["ranking"][:k]:
            used += len(documents[doc])
            if budget is not None and used > budget:
                break
            retrieved.add(doc)
        result[qid] = sum(not retrieved.isdisjoint(g) for g in groups) / len(groups)
    return result


def _chunk(args):
    sources, evidence = read_jsonl(args.sources), read_jsonl(args.evidence)
    corpus, queries = build_chunks(sources, evidence, size=args.size, overlap=args.overlap)
    inputs = {Path(path).resolve() for path in (args.sources, args.evidence)}
    targets = [Path(args.out) / name for name in ("corpus.jsonl", "queries.jsonl")]
    if any(path.resolve() in inputs for path in targets):
        raise ValueError("Choose a different output directory to preserve source files")
    write_jsonl(targets[0], corpus)
    write_jsonl(targets[1], queries)
    print(f"{len(corpus)} chunks and {len(queries)} queries written to {args.out}")
    return 0


def add_parser(subparsers):
    """Register the chunk command on the shared CLI."""
    parser = subparsers.add_parser("chunk", help="Map evidence spans to overlapping chunks")
    parser.add_argument("--sources", type=Path, required=True, help="Source documents JSONL")
    parser.add_argument("--evidence", type=Path, required=True, help="Annotated queries JSONL")
    parser.add_argument("--size", type=int, default=500, help="Window in characters (default 500)")
    parser.add_argument("--overlap", type=int, default=80, help="Shared characters (default 80)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.set_defaults(func=_chunk)
