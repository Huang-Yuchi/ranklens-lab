"""Strict, lossless UTF-8 interchange. Unknown judgments are never zero-filled."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path


def identifier(value, field="id"):
    """Reject lossy ID coercions, accidental whitespace and empty values."""
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a non-empty, trimmed string")
    return value


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _invalid(token):
    raise ValueError(f"non-finite value {token}")


def _float(token):
    value = float(token)
    if not math.isfinite(value):
        _invalid(token)
    return value


def read_json(path: str | Path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(
            stream, object_pairs_hook=_unique, parse_constant=_invalid, parse_float=_float
        )


def read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(
                    line, object_pairs_hook=_unique, parse_constant=_invalid, parse_float=_float
                )
                if not isinstance(item, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            records.append(item)
    return records


def write_text(path: str | Path, text: str):
    """Publish complete files, including on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8", newline="\n"
    ) as tmp:
        try:
            tmp.write(text)
        except BaseException:
            tmp.close()
            Path(tmp.name).unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write_jsonl(path: str | Path, records: Iterable[dict]):
    write_text(
        path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records)
    )


def index_by_id(records, kind="record"):
    index = {}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError(f"expected {kind} object")
        key = identifier(row.get("id"), f"{kind} id")
        if key in index:
            raise ValueError(f"duplicate {kind} id {key!r}")
        index[key] = row
    if not index:
        raise ValueError(f"no {kind} records")
    return index


def texts(records, field):
    result = {}
    for key, row in index_by_id(records, field).items():
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key}: expected non-empty {field}")
        result[key] = value
    return result


def load_corpus(path):
    return texts(read_jsonl(path), "text")


def validate_grade(grade):
    if type(grade) is not int or not 0 <= grade <= 3:
        raise ValueError("grade must be an integer in 0..3")


def validate_queries(records, corpus=None):
    if not isinstance(records, list):
        raise ValueError("queries must be a list")
    queries = texts(records, "query")
    for row in records:
        key = row["id"]
        if not isinstance(row.get("qrels"), dict):
            raise ValueError(f"{key}: missing qrels object (explicitly use {{}} for no answer)")
        for doc, grade in row["qrels"].items():
            identifier(doc, "qrels document id")
            validate_grade(grade)
            if corpus is not None and doc not in corpus:
                raise ValueError(f"{key}: unknown qrels document {doc!r}")
    return queries


def validate_hints(hints, queries, corpus=None):
    if set(hints) - set(queries):
        raise ValueError("unknown query ID in hints")
    for docs in hints.values():
        if not isinstance(docs, (set, list, tuple, frozenset)):
            raise ValueError("hint documents must be a collection of IDs")
        for doc in docs:
            identifier(doc, "hint document id")
            if corpus is not None and doc not in corpus:
                raise ValueError(f"unknown hint document {doc!r}")


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_runs(runs, *, queries=None, corpus=None):
    if not isinstance(runs, list):
        raise ValueError("runs must be a list")
    indexed = index_by_id(runs, "run")
    if queries is not None and set(queries) != set(indexed):
        missing = sorted(set(queries) - set(indexed))[:3]
        extra = sorted(set(indexed) - set(queries))[:3]
        raise ValueError(f"query ID mismatch: missing={missing}, extra={extra}")
    for key, row in indexed.items():
        ids = row.get("ranking")
        if not isinstance(ids, list):
            raise ValueError(f"{key}: ranking must be a list")
        for doc in ids:
            identifier(doc, "ranked document id")
            if corpus is not None and doc not in corpus:
                raise ValueError(f"{key}: unknown ranked document {doc!r}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{key}: duplicate ranked document")
        if "scores" in row:
            scores = row["scores"]
            if (
                not isinstance(scores, list)
                or len(scores) != len(ids)
                or not all(map(_finite, scores))
            ):
                raise ValueError(f"{key}: scores must align with ranking and be finite")
            if any(a < b for a, b in zip(scores, scores[1:], strict=False)):
                raise ValueError(f"{key}: scores must be descending")
        for field in ("latency_ms", "rerank_ms"):
            if field in row and (not _finite(row[field]) or row[field] < 0):
                raise ValueError(f"{key}: invalid {field}")
        if "scored_pairs" in row and (
            type(row["scored_pairs"]) is not int or row["scored_pairs"] < 0
        ):
            raise ValueError(f"{key}: invalid scored_pairs")
    return runs
