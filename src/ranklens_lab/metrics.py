"""Paired retrieval evaluation. All relevance metrics are truncated at the same k."""

from __future__ import annotations

import math
import random
from collections import Counter
from statistics import fmean

from .data import index_by_id, validate_hints, validate_queries, validate_runs

METRICS = ("hit", "recall", "precision", "mrr", "ndcg")
STATUSES = ("gained", "lost", "stable_hit", "missed", "unanswerable")


def _dcg(grades):
    return sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))


def score(qrels: dict[str, int], ranking: list[str], k: int) -> dict[str, float]:
    """Compute scores for a validated ranking; exclude queries without positives."""
    positives = sum(v > 0 for v in qrels.values())
    if not positives:
        return {}
    grades = [qrels.get(doc, 0) for doc in ranking[:k]]
    n = sum(g > 0 for g in grades)
    first = next((1 / i for i, g in enumerate(grades, 1) if g), 0.0)
    return dict(
        hit=float(n > 0),
        recall=n / positives,
        precision=n / k,
        mrr=first,
        ndcg=_dcg(grades) / _dcg(sorted(qrels.values(), reverse=True)[:k]),
    )


def _percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)]


def _intervals(rows, samples, seed):
    if not samples or not rows:
        return {}
    rng = random.Random(seed)
    n = len(rows)
    distributions = {}
    cache = {}
    # Use the same query indices for all metrics and both runs.
    initial = rng.getstate()
    for key in METRICS:
        diff = tuple(r["after"][key] - r["before"][key] for r in rows)
        if diff not in cache:
            rng.setstate(initial)
            if min(diff) == max(diff):
                cache[diff] = [diff[0], diff[0]]
            else:
                estimates = [fmean(rng.choices(diff, k=n)) for _ in range(samples)]
                cache[diff] = [_percentile(estimates, p) for p in (0.025, 0.975)]
        distributions[key] = cache[diff]
    return distributions


def _row(item, base, cand, k, hints):
    qrels = item["qrels"]
    before, after = (score(qrels, ids, k) for ids in (base, cand))
    tags = []
    if not after:
        status = "unanswerable"
        if cand:
            tags.append("returned_for_unanswerable")
    else:
        status = {(0, 0): "missed", (1, 0): "lost", (0, 1): "gained", (1, 1): "stable_hit"}[
            before["hit"], after["hit"]
        ]
        if not after["hit"]:
            tags.append(
                "below_cutoff" if any(qrels.get(doc, 0) for doc in cand) else "absent_from_pool"
            )
    if set(base) != set(cand):
        tags.append("pool_changed")
    elif base != cand:
        tags.append("reordered")
    if not cand:
        tags.append("empty_result")
    elif cand[0] not in qrels:
        tags.append("unjudged_top")
    elif qrels[cand[0]] == 0:
        tags.append("known_negative_top")
    flagged = [doc for doc in cand[:k] if doc in hints and doc not in qrels]
    if flagged:
        tags.append("possible_missing_label")
    return dict(
        id=item["id"],
        query=item["query"],
        qrels=qrels.copy(),
        baseline=base.copy(),
        candidate=cand.copy(),
        status=status,
        before=before,
        after=after,
        tags=tags,
        hints=flagged,
    )


def _aggregate(records, rows, side, no_answer):
    metrics = {key: fmean(r[side][key] for r in rows) for key in METRICS} if rows else {}
    latencies = [r["latency_ms"] for r in records if "latency_ms" in r]
    if len(latencies) == len(records):
        metrics.update(p50_ms=_percentile(latencies, 0.5), p95_ms=_percentile(latencies, 0.95))
    if no_answer:
        metrics["false_return_rate"] = fmean(
            bool(r["ranking"]) for r in records if r["id"] in no_answer
        )
    if all("scored_pairs" in r for r in records):
        metrics["mean_pairs"] = fmean(r["scored_pairs"] for r in records)
    return metrics


def compare(
    queries: list[dict],
    baseline: list[dict],
    candidate: list[dict],
    *,
    k: int = 1,
    samples: int = 1000,
    seed: int = 42,
    corpus: dict[str, str] | None = None,
    hints: dict[str, set[str]] | None = None,
) -> dict:
    """Compare complete runs paired by ID. Hints flag candidates but never modify scores."""
    if type(k) is not int or k < 1 or type(samples) is not int or samples < 0:
        raise ValueError("k must be positive and samples must be non-negative integers")
    ids = validate_queries(queries, corpus)
    runs = []
    for run in (baseline, candidate):
        validate_runs(run, queries=ids, corpus=corpus)
        runs.append(index_by_id(run))
    hints = hints or {}
    validate_hints(hints, ids, corpus)
    rows = [
        _row(q, runs[0][qid]["ranking"], runs[1][qid]["ranking"], k, hints.get(qid, set()))
        for q in queries
        for qid in (q["id"],)
    ]
    judged = [r for r in rows if r["after"]]
    no_answer = {r["id"] for r in rows if not r["after"]}
    b = _aggregate(baseline, judged, "before", no_answer)
    c = _aggregate(candidate, judged, "after", no_answer)
    counts = Counter(r["status"] for r in rows)
    return dict(
        schema_version=1,
        k=k,
        samples=samples,
        seed=seed,
        baseline=b,
        candidate=c,
        delta={key: c[key] - b[key] for key in b if key in c},
        ci95=_intervals(judged, samples, seed),
        counts={s: counts[s] for s in STATUSES},
        rows=rows,
    )


def gate(report, *, max_lost=None, min_delta=None, max_p95_ms=None):
    """Return all failed release conditions. Missing required measurements fail closed."""
    failures = []
    if max_lost is not None:
        if type(max_lost) is not int or max_lost < 0:
            raise ValueError("max_lost must be a non-negative integer")
        if "hit" not in report["delta"]:
            failures.append("lost count unavailable without labeled positives")
        elif report["counts"]["lost"] > max_lost:
            failures.append(f"lost queries exceed {max_lost}")
    for metric, threshold in (min_delta or {}).items():
        if metric not in METRICS or not math.isfinite(threshold):
            raise ValueError("invalid minimum delta")
        if report["delta"].get(metric, -math.inf) < threshold:
            failures.append(f"{metric} delta below {threshold} or unavailable")
    if max_p95_ms is not None:
        if max_p95_ms < 0 or not math.isfinite(max_p95_ms):
            raise ValueError("max_p95_ms must be finite and non-negative")
        if report["candidate"].get("p95_ms", math.inf) > max_p95_ms:
            failures.append(f"candidate p95 exceeds {max_p95_ms} ms or unavailable")
    return failures
