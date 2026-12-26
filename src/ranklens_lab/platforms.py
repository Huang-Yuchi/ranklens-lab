"""Offline adapters for Dify and RAGFlow retrieval responses."""

from __future__ import annotations

import math
from collections.abc import Iterable

from .data import identifier, validate_runs

_DIFY_IDS = ("metadata.segment_id", "segment_id", "metadata.chunk_id", "chunk_id", "id")


def _get(obj: dict, key: str):
    for part in key.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def _hits(value, field: str) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(hit, dict) for hit in value):
        raise ValueError(f"expected a list of objects in {field}")
    return value


def _check_status(obj: dict) -> None:
    if obj.get("error") or obj.get("status", "succeeded") not in ("succeeded", 200):
        raise ValueError("Dify returned an error or an incomplete workflow")


def _dify_hits(payload: dict) -> list[dict]:
    if not isinstance(payload, dict):
        raise ValueError("expected a Dify response object")
    _check_status(payload)
    if "code" in payload and payload["code"] != 0:
        raise ValueError("Dify returned an error code")
    if "records" in payload:
        return _hits(payload["records"], "records")
    if "result" in payload:
        return _hits(payload["result"], "result")
    if isinstance(payload.get("metadata"), dict) and "retriever_resources" in payload["metadata"]:
        return _hits(payload["metadata"]["retriever_resources"], "metadata.retriever_resources")
    data = payload.get("data", payload)
    if not isinstance(data, dict):
        raise ValueError("invalid Dify workflow data")
    _check_status(data)
    return _hits(_get(data, "outputs.result"), "outputs.result")


def _ragflow_hits(payload: dict | list[dict]) -> Iterable[dict]:
    pages = payload if isinstance(payload, list) else [payload]
    if not pages:
        raise ValueError("expected at least one RAGFlow page")
    for number, page in enumerate(pages, 1):
        if not isinstance(page, dict) or type(page.get("code")) is not int or page["code"] != 0:
            raise ValueError(f"RAGFlow page {number} requires a successful response with code 0")
        yield from _hits(_get(page, "data.chunks"), f"page {number} data.chunks")


def _convert(
    query_id: str, hits: Iterable[dict], *, id_key: str | None, dify: bool
) -> tuple[dict, dict[str, str]]:
    identifier(query_id, "query ID")
    if id_key is not None and (
        not isinstance(id_key, str)
        or any(not part or part.strip() != part for part in id_key.split("."))
    ):
        raise ValueError("id_key must be a dotted field path")
    corpus: dict[str, str] = {}
    scores: list[float] = []
    for position, hit in enumerate(hits, 1):
        if dify and "segment" in hit:
            keys = ("segment.id",)
            text = _get(hit, "segment.content")
        else:
            keys = _DIFY_IDS if dify else ("id", "chunk_id")
            text = hit.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"missing or blank content at rank {position}")
        paths = (id_key,) if id_key else keys
        value = next((v for key in paths if (v := _get(hit, key)) is not None), None)
        doc = identifier(value, f"chunk ID at rank {position} (supply id_key if needed)")
        if doc in corpus:
            raise ValueError(f"duplicate chunk ID at rank {position}")
        corpus[doc] = text

        score = hit.get("score", _get(hit, "metadata.score")) if dify else hit.get("similarity")
        if score is not None:
            if type(score) not in (float, int):
                raise ValueError(f"invalid score at rank {position}")
            try:
                score = float(score)
            except OverflowError as exc:
                raise ValueError(f"score out of range at rank {position}") from exc
            if not math.isfinite(score):
                raise ValueError(f"nonfinite score at rank {position}")
            scores.append(score)

    row = {"id": query_id, "ranking": list(corpus)}
    # Some pipelines reorder after scoring. Preserve the order the caller actually saw.
    if (
        scores
        and len(scores) == len(corpus)
        and all(a >= b for a, b in zip(scores, scores[1:], strict=False))
    ):
        row["scores"] = scores
    validate_runs([row], corpus=corpus)
    return row, corpus


def from_dify(
    query_id: str, payload: dict, *, id_key: str | None = None
) -> tuple[dict, dict[str, str]]:
    """Read a Dify knowledge, workflow or chat response into one run row and chunk map.

    For external knowledge bases, pass a stable ID path such as metadata.passage_id.
    The path is relative to a result record, including the segment prefix when present.
    """
    return _convert(query_id, _dify_hits(payload), id_key=id_key, dify=True)


def from_ragflow(
    query_id: str, payload: dict | list[dict], *, id_key: str | None = None
) -> tuple[dict, dict[str, str]]:
    """Read one successful RAGFlow retrieval response or ordered pages for one query.

    Only the supplied chunks are evaluated. More matches may exist on the server.
    """
    return _convert(query_id, _ragflow_hits(payload), id_key=id_key, dify=False)
