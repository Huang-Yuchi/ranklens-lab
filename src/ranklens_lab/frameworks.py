"""Convert live or serialized LangChain and LlamaIndex retrieval results.

No framework imports or network requests. Input order always defines rank.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from numbers import Real
from typing import Any

from .data import identifier, validate_runs
from .retrieval import Scorer, rerank

IdKey = str | Callable[[Any], str] | None
Capture = tuple[dict, dict[str, str]]
SCORE_MODES = ("auto", "similarity", "distance", "discard")


def _field(obj, key, default=None):
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _document_id(doc, id_key, attrs):
    if callable(id_key):
        return identifier(id_key(doc), "callback document id")
    meta = _field(doc, "metadata", {})
    if not isinstance(meta, Mapping):
        raise ValueError("metadata must be a mapping")
    if id_key is not None:
        return identifier(meta.get(id_key), f"metadata[{id_key!r}]")
    for obj, fields in ((doc, attrs), (meta, ("id", "doc_id"))):
        for field in fields:
            value = _field(obj, field)
            if value is not None:
                return identifier(value, "document id")
    raise ValueError("missing stable document ID; specify id_key or assign IDs before export")


def _langchain(item, id_key):
    if isinstance(item, (list, tuple)):
        if len(item) != 2:
            raise ValueError("expected (Document, score)")
        doc, score = item
    elif isinstance(item, Mapping) and "document" in item:
        doc, score = item["document"], item.get("score")
    else:
        doc, score = item, _field(item, "score")
    # LangChain to_json() wraps the actual document in constructor kwargs.
    # Read the data only; never deserialize or execute a named constructor.
    if isinstance(doc, Mapping) and doc.get("type") == "constructor":
        doc = doc.get("kwargs")
    return _document_id(doc, id_key, ("id",)), _field(doc, "page_content"), score


def _llamaindex(item, id_key):
    node = _field(item, "node")
    if node is None:
        raise ValueError("expected a NodeWithScore with a node field")
    text = _field(node, "text")
    if text is None:
        text = _field(_field(node, "text_resource"), "text")
    doc_id = _document_id(node, id_key, ("node_id", "id_"))
    return doc_id, text, _field(item, "score")


def _convert(query_id, results, extract, id_key, deduplicate, score_mode):
    identifier(query_id, "query id")
    if id_key is not None and not callable(id_key):
        identifier(id_key, "id_key")
    if score_mode not in SCORE_MODES:
        raise ValueError(f"score_mode must be one of {SCORE_MODES}")
    if not isinstance(results, Iterable) or isinstance(results, (str, bytes, Mapping)):
        raise ValueError("expected an iterable of retrieval results")
    corpus, scores = {}, []
    for rank, item in enumerate(results, 1):
        try:
            key, text, value = extract(item, id_key)
            if not isinstance(text, str) or not text.strip():
                raise ValueError("expected non-empty document text")
            if key in corpus:
                if corpus[key] != text:
                    raise ValueError(f"conflicting text for {key!r}; use a chunk-level ID")
                if not deduplicate:
                    raise ValueError(f"duplicate document {key!r}")
                continue
            corpus[key] = text
            if value is None or score_mode == "discard":
                if score_mode in ("similarity", "distance"):
                    raise ValueError(f"{score_mode} requires scores for all results")
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError("expected a finite numeric score")
            scores.append(float(-value if score_mode == "distance" else value))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{query_id}, rank {rank}: {exc}") from exc

    run = {"id": query_id, "ranking": list(corpus)}
    if scores and len(scores) == len(corpus):
        descending = all(a >= b for a, b in zip(scores, scores[1:], strict=False))
        if descending or score_mode != "auto":
            run["scores"] = scores
    validate_runs([run], corpus=corpus)
    return run, corpus


def from_langchain(
    query_id: str,
    results: Iterable,
    *,
    id_key: IdKey = None,
    deduplicate: bool = False,
    score_mode: str = "auto",
) -> Capture:
    """Convert Documents or (Document, score) pairs into (run row, ID-to-text map)."""
    return _convert(query_id, results, _langchain, id_key, deduplicate, score_mode)


def from_llamaindex(
    query_id: str,
    results: Iterable,
    *,
    id_key: IdKey = None,
    deduplicate: bool = False,
    score_mode: str = "auto",
) -> Capture:
    """Convert text NodeWithScore results into (run row, ID-to-text map)."""
    return _convert(query_id, results, _llamaindex, id_key, deduplicate, score_mode)


def rerank_results(
    query: str,
    results: Iterable,
    scorer: Scorer,
    *,
    framework: str,
    id_key: IdKey = None,
    score_mode: str = "auto",
    depth: int = 10,
    margin: float | None = None,
) -> list:
    """Return a reordered list of original framework objects, retaining original scores."""
    adapters = {"langchain": from_langchain, "llamaindex": from_llamaindex}
    if framework not in adapters:
        raise ValueError("framework must be 'langchain' or 'llamaindex'")
    if not isinstance(results, Iterable) or isinstance(results, (str, bytes, Mapping)):
        raise ValueError("expected an iterable of retrieval results")
    items = list(results)
    run, corpus = adapters[framework]("query", items, id_key=id_key, score_mode=score_mode)
    if not items:
        return []
    by_id = dict(zip(run["ranking"], items, strict=True))
    ranked = rerank(corpus, {"query": query}, [run], scorer, depth=depth, margin=margin)[0]
    return [by_id[doc] for doc in ranked["ranking"]]
