"""Replay prefix and margin policies on fully scored, fixed candidate pools."""

from __future__ import annotations

from .data import index_by_id, validate_queries, validate_runs
from .metrics import compare
from .retrieval import rerank


def sweep(queries, baseline, scored, *, depths=(5, 10), margins=(None,), k=10):
    """Estimate ranking quality and pair counts without approximating wall-clock time.

    Assumes query-document scores are independent of other documents in a batch.
    A partial or gated run cannot serve as the reference score table.
    """
    ids = validate_queries(queries)
    validate_runs(baseline, queries=ids)
    validate_runs(scored, queries=ids)
    result = index_by_id(scored)
    for source in baseline:
        key = source["id"]
        row = result[key]
        n = len(source["ranking"])
        if set(row["ranking"]) != set(source["ranking"]):
            raise ValueError(f"{key}: candidate pools differ")
        if n > 1 and ("scores" not in row or row.get("scored_pairs", n) != n):
            raise ValueError(f"{key}: need scores for every candidate")
    # Keys as synthetic text let us reuse rerank's exact skip rule and tie handling.
    corpus = {doc: doc for r in baseline for doc in r["ranking"]}
    if not corpus:
        raise ValueError("no candidate documents")
    lookup = {
        r["id"]: dict(zip(r["ranking"], r["scores"], strict=True))
        for r in scored
        if len(r["ranking"]) > 1
    }

    def scorer(pairs):
        return [lookup[q][d] for q, d in pairs]

    table = []
    for depth in depths:
        for margin in margins:
            simulated = rerank(
                corpus, {q: q for q in ids}, baseline, scorer, depth=depth, margin=margin
            )
            pairs = sum(r["scored_pairs"] for r in simulated)
            report = compare(queries, baseline, simulated, k=k, samples=0)
            top = compare(queries, baseline, simulated, k=1, samples=0)
            table.append(
                dict(
                    depth=depth,
                    margin=margin,
                    scored_pairs=pairs,
                    hit1=top["candidate"].get("hit"),
                    gained1=top["counts"]["gained"],
                    lost1=top["counts"]["lost"],
                    k=k,
                    ndcg=report["candidate"].get("ndcg"),
                    mrr=report["candidate"].get("mrr"),
                )
            )
    return table
