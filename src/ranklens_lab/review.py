"""Review provenance and conservative mining for pairwise learning."""

from __future__ import annotations

import copy
import unicodedata
from collections import defaultdict

from .data import (
    identifier,
    index_by_id,
    validate_grade,
    validate_hints,
    validate_queries,
    validate_runs,
)


def _norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def hint_map(rows):
    """External weak-positive evidence is for triage only."""
    hints = defaultdict(set)
    for row in rows:
        hints[identifier(row.get("id"))].add(identifier(row.get("doc_id"), "doc_id"))
    return dict(hints)


def apply_reviews(queries, corpus, decisions, *, replace=False):
    """Return a new judgment set. Conflicting grades require explicit adjudication."""
    validate_queries(queries, corpus)
    output = copy.deepcopy(queries)
    by_id = index_by_id(output)
    seen = set()
    for item in decisions:
        key, doc = identifier(item.get("id")), identifier(item.get("doc_id"), "doc_id")
        if key not in by_id or doc not in corpus:
            raise ValueError(f"unknown query/document pair {key}/{doc}")
        if (key, doc) in seen:
            raise ValueError(f"duplicate decision for {key}/{doc}")
        seen.add((key, doc))
        grade = item.get("grade")
        validate_grade(grade)
        labels = by_id[key]["qrels"]
        if doc in labels and grade != labels[doc] and not replace:
            raise ValueError(f"grade conflict for {key}/{doc}; adjudicate before using --replace")
        labels[doc] = grade
    return output


def mine(queries, corpus, runs, *, limit=3, hints=None, allow_unjudged=False):
    """Return (training pairs, review queue). Only explicit zeros are negatives by default."""
    ids = validate_queries(queries, corpus)
    validate_runs(runs, queries=ids, corpus=corpus)
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be positive")
    hints = hints or {}
    validate_hints(hints, ids, corpus)
    indexed = index_by_id(runs)
    positives = defaultdict(set)
    for key, docs in hints.items():
        positives[_norm(ids[key])].update(_norm(corpus[d]) for d in docs)
    for item in queries:
        positives[_norm(item["query"])].update(
            _norm(corpus[d]) for d, g in item["qrels"].items() if g > 0
        )
    pairs, queue = [], []
    for item in queries:
        key, q, labels = item["id"], item["query"], item["qrels"]
        gold = sorted((d for d, g in labels.items() if g > 0), key=lambda d: (-labels[d], d))
        n = 0
        used = set()
        for i, doc in enumerate(indexed[key]["ranking"], 1):
            if labels.get(doc, 0) > 0:
                continue
            text = _norm(corpus[doc])
            risk = doc in hints.get(key, set()) or text in positives[_norm(q)]
            if risk or doc not in labels:
                queue.append(
                    dict(
                        id=key,
                        doc_id=doc,
                        rank=i,
                        query=q,
                        text=corpus[doc],
                        reason="possible_positive" if risk else "unjudged",
                    )
                )
                if risk or not allow_unjudged:
                    continue
            if not gold or n >= limit or text in used:
                continue
            used.add(text)
            pos = gold[n % len(gold)]
            pairs.append(
                dict(
                    id=key,
                    query=q,
                    positive_id=pos,
                    negative_id=doc,
                    positive=corpus[pos],
                    negative=corpus[doc],
                    rank=i,
                    source="judged" if doc in labels else "weak",
                )
            )
            n += 1
    return pairs, queue
