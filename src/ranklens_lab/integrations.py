"""Collect complete ranked runs without importing frameworks or contacting services."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .data import identifier, index_by_id, read_json, read_jsonl, validate_runs, write_jsonl
from .frameworks import SCORE_MODES, from_langchain, from_llamaindex
from .platforms import from_dify, from_ragflow

ADAPTERS = {
    "langchain": from_langchain,
    "llamaindex": from_llamaindex,
    "dify": from_dify,
    "ragflow": from_ragflow,
}


def _append(target, incoming):
    for doc, text in incoming.items():
        if doc in target and target[doc] != text:
            raise ValueError(f"conflicting text for {doc!r}. Use stable, versioned chunk IDs")
        target[doc] = text


def merge_corpora(*corpora: dict[str, str]) -> dict[str, str]:
    """Union documents without silently changing the evidence behind an ID."""
    merged = {}
    for corpus in corpora:
        _append(merged, corpus)
    return merged


def collect(
    source: str, records: Iterable[dict], *, id_key=None, score_mode="auto", deduplicate=False
) -> tuple[list[dict], dict[str, str]]:
    """Convert {id, payload, latency_ms?} records in query order. Never infer qrels."""
    if source not in ADAPTERS:
        raise ValueError(f"unsupported source {source!r}")
    options = {"id_key": id_key}
    if source in {"langchain", "llamaindex"}:
        options.update(score_mode=score_mode, deduplicate=deduplicate)
    elif score_mode != "auto" or deduplicate:
        raise ValueError("--score-mode and --deduplicate are for LangChain and LlamaIndex only")
    if id_key is not None and not callable(id_key):
        identifier(id_key, "id_key")
    rows, corpus = [], {}
    for key, record in index_by_id(records, "capture").items():
        if "payload" not in record:
            raise ValueError(f"{key}: expected payload. For a single JSON response use --query-id")
        try:
            row, docs = ADAPTERS[source](key, record["payload"], **options)
            _append(corpus, docs)
        except ValueError as exc:
            raise ValueError(f"{source} query {key!r}: {exc}") from exc
        if "latency_ms" in record:
            row["latency_ms"] = record["latency_ms"]
        rows.append(row)
    validate_runs(rows, corpus=corpus)
    return rows, corpus


def _import(args):
    records = (
        [{"id": args.query_id, "payload": read_json(args.input)}]
        if args.query_id is not None
        else read_jsonl(args.input)
    )
    run, docs = collect(
        args.source,
        records,
        id_key=args.id_key,
        deduplicate=args.deduplicate,
        score_mode=args.score_mode,
    )
    out = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("choose an empty or new directory for --out")
    write_jsonl(out / "run.jsonl", run)
    write_jsonl(out / "corpus.jsonl", ({"id": key, "text": text} for key, text in docs.items()))
    print(f"{len(run)} queries, {len(docs)} distinct passages. Saved to {out}")
    if not docs:
        print("No passages returned. Omit this empty corpus when comparing.")
    return 0


def add_parser(subparsers):
    p = subparsers.add_parser(
        "import-run", help="Normalize framework results into run.jsonl and corpus.jsonl"
    )
    p.add_argument("--source", choices=ADAPTERS, required=True)
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL captures, or a raw JSON response with --query-id",
    )
    p.add_argument("--query-id", help="read one response JSON instead of JSONL")
    p.add_argument(
        "--id-key", help="metadata key for Python frameworks or result path for Dify/RAGFlow"
    )
    p.add_argument(
        "--score-mode", choices=SCORE_MODES, default="auto", help="framework score convention"
    )
    p.add_argument(
        "--deduplicate", action="store_true", help="collapse identical framework duplicates"
    )
    p.add_argument("--out", type=Path, required=True, help="new or empty destination")
    p.set_defaults(func=_import)
