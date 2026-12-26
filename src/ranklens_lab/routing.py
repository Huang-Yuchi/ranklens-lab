"""Learn how much ranking quality each prefix buys, then spend a batch budget."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Mapping
from statistics import fmean
from time import perf_counter

from .data import identifier, index_by_id, validate_queries, validate_runs
from .metrics import score
from .retrieval import Scorer, _number, tokenize

_VERSION = "ranklens_lab.router.v1"
_MLP_VERSION = "ranklens_lab.router.mlp.v1"
_MAX_HIDDEN = 256
_FEATURES = (
    "log_query_tokens",
    "asinh_top_score",
    "log_top_gap",
    "relative_gap",
    "gap_share",
    "log_score_range",
    "top_surprisal",
)
_MAX_ACTIONS = 32
_MAX_UNITS = 250_000
_MAX_CELLS = 24_000_000
_MAX_TRANSITIONS = 80_000_000


def _fingerprint(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _queries(texts):
    return {
        _fingerprint(" ".join(unicodedata.normalize("NFKC", text).casefold().split()))
        for text in texts.values()
    }


def _finite(value):
    return type(value) in (int, float) and -1e100 <= value <= 1e100


def _settings(depths, k):
    if (
        not isinstance(depths, (tuple, list))
        or not 1 <= len(depths) <= _MAX_ACTIONS
        or any(type(d) is not int or d < 2 for d in depths)
        or len(set(depths)) != len(depths)
    ):
        raise ValueError(f"depths must contain 1..{_MAX_ACTIONS} distinct integers of at least 2")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")


def _features(text, row):
    scores = row.get("scores")
    if not scores:
        raise ValueError(f"{row['id']}: router needs first-stage scores")
    top = scores[0]
    gap = top - scores[1]
    spread = top - scores[-1]
    if not math.isfinite(spread):
        raise ValueError(f"{row['id']}: non-finite score range")
    return [
        math.log1p(len(tokenize(text))),
        math.asinh(top),
        math.log1p(gap),
        gap / max(1.0, abs(top), abs(scores[1])),
        gap / spread if spread else 0.0,
        math.log1p(spread),
        math.log(math.fsum(math.exp(s - top) for s in scores)),
    ]


def _full_scores(baseline, scored):
    validate_runs(scored, queries=index_by_id(baseline))
    by_id = index_by_id(scored)
    lookup = {}
    for row in baseline:
        qid = row["id"]
        result = by_id[qid]
        n = len(row["ranking"])
        if set(row["ranking"]) != set(result["ranking"]):
            raise ValueError(f"{qid}: candidate pools differ")
        if n > 1:
            if "scores" not in result or result.get("scored_pairs", n) != n:
                raise ValueError(f"{qid}: need independent scores for every candidate")
            lookup[qid] = dict(zip(result["ranking"], result["scores"], strict=True))
    return lookup


def _prefix(ranking, values, depth):
    # Break equal reranker scores in *baseline* order, regardless of score file order.
    return sorted(ranking[:depth], key=values.__getitem__, reverse=True) + ranking[depth:]


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _cholesky(columns, alpha):
    """Factor X^T X + alpha I once for all depth heads."""
    lower = []
    for i, x in enumerate(columns):
        row = []
        for j in range(i):
            row.append((_dot(x, columns[j]) - _dot(row, lower[j][:j])) / lower[j][j])
        residual = _dot(x, x) + alpha - _dot(row, row)
        if residual <= 0:
            raise ValueError("unstable normal equations, increase alpha")
        row.append(math.sqrt(residual))
        lower.append(row)
    return lower


def _head(columns, lower, targets):
    intercept = fmean(targets)
    centered = [y - intercept for y in targets]
    weights = []
    for col, row in zip(columns, lower, strict=True):
        weights.append((_dot(col, centered) - _dot(weights, row[:-1])) / row[-1])
    for i in reversed(range(len(weights))):
        offset = math.fsum(lower[j][i] * weights[j] for j in range(i + 1, len(weights)))
        weights[i] = (weights[i] - offset) / lower[i][i]
    return {"intercept": intercept, "weights": weights}


def fit_router(
    queries: list[dict],
    baseline: list[dict],
    scored: list[dict],
    *,
    depths=(2, 5, 10),
    k: int = 10,
    alpha: float = 20.0,
) -> dict:
    """Fit one standardized ridge head per action on disjoint calibration queries.

    Each target is the measured nDCG@k change from reranking a prefix. A
    positive label outside the candidate pool still gives a training example
    with zero gain. Queries without positives do not define nDCG.
    """
    if not _finite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite (at most 1e100)")
    model, columns, targets = _calibration(queries, baseline, scored, depths, k)
    lower = _cholesky(columns, alpha)
    return {
        "format": _VERSION,
        "alpha": alpha,
        **model,
        "heads": [_head(columns, lower, ys) for ys in targets],
    }


def _calibration(queries, baseline, scored, depths, k):
    """Build identical feature columns, prefix targets and split guards for both routers."""
    _settings(depths, k)
    depths = sorted(depths)
    texts = validate_queries(queries)
    validate_runs(baseline, queries=texts)
    scores = _full_scores(baseline, scored)
    labels = index_by_id(queries)
    inputs = []
    targets = [[] for _ in depths]
    for row in sorted(baseline, key=lambda r: r["id"]):
        qid = row["id"]
        ranking = row["ranking"]
        if len(ranking) < 2:
            continue
        features = _features(texts[qid], row)
        qrels = labels[qid]["qrels"]
        before = score(qrels, ranking, k)
        if not before:
            continue
        inputs.append(features)
        for depth, ys in zip(depths, targets, strict=True):
            after = _prefix(ranking, scores[qid], depth)
            ys.append(score(qrels, after, k)["ndcg"] - before["ndcg"])
    if not inputs:
        raise ValueError("need at least one calibration query with a positive and two candidates")
    means, scales, columns = [], [], []
    for col in zip(*inputs, strict=True):
        mean = fmean(col)
        scale = math.sqrt(fmean((x - mean) ** 2 for x in col)) or 1.0
        means.append(mean)
        scales.append(scale)
        columns.append([(x - mean) / scale for x in col])
    model = {
        "k": k,
        "depths": depths,
        "features": list(_FEATURES),
        "mean": means,
        "scale": scales,
        "fitted_ids": sorted(map(_fingerprint, texts)),
        "fitted_queries": sorted(_queries(texts)),
        "n_train": len(inputs),
    }
    return model, columns, targets


def _check_model(model):
    def digests(values):
        return (
            isinstance(values, list)
            and all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in values)
            and len(set(values)) == len(values)
        )

    def vector(values, size):
        return isinstance(values, list) and len(values) == size and all(map(_finite, values))

    def layer(heads, rows, cols):
        return (
            isinstance(heads, list)
            and len(heads) == rows
            and all(
                isinstance(h, dict)
                and _finite(h.get("intercept"))
                and vector(h.get("weights"), cols)
                for h in heads
            )
        )

    if not isinstance(model, dict) or model.get("format") not in (_VERSION, _MLP_VERSION):
        raise ValueError("unknown router format")
    depths = model.get("depths")
    _settings(depths, model.get("k"))
    size = len(_FEATURES)
    if model["format"] == _MLP_VERSION:
        hidden = model.get("hidden")
        if not isinstance(hidden, list) or not 1 <= len(hidden) <= _MAX_HIDDEN:
            raise ValueError("invalid router hidden layer")
        if not layer(hidden, len(hidden), size):
            raise ValueError("invalid router hidden weights")
        size = len(hidden)
    elif not _finite(model.get("alpha")) or model["alpha"] <= 0:
        raise ValueError("invalid router alpha")
    heads, ids = model.get("heads"), model.get("fitted_ids")
    queries = model.get("fitted_queries")
    if (
        model.get("features") != list(_FEATURES)
        or not vector(model.get("mean"), len(_FEATURES))
        or not vector(model.get("scale"), len(_FEATURES))
        or min(model["scale"]) <= 0
        or depths != sorted(depths)
        or not layer(heads, len(depths), size)
        or not digests(ids)
        or not digests(queries)
        or not 1 <= len(queries) <= len(ids)
        or type(model.get("n_train")) is not int
        or not 1 <= model["n_train"] <= len(ids)
    ):
        raise ValueError("invalid router model")


def _check_batch(query_texts, baseline):
    if not isinstance(query_texts, Mapping):
        raise ValueError("query_texts must map IDs to query text")
    for qid, text in query_texts.items():
        identifier(qid, "query id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{qid}: expected non-empty query text")
    validate_runs(baseline, queries=query_texts)


def predict(
    model: dict,
    query_texts: Mapping[str, str],
    baseline: list[dict],
    *,
    allow_text_overlap: bool = False,
) -> dict[str, dict]:
    """Estimate nDCG gain by *actual* prefix length using first-stage inputs alone."""
    _check_model(model)
    _check_batch(query_texts, baseline)
    if set(model["fitted_ids"]).intersection(map(_fingerprint, query_texts)):
        raise ValueError("calibration and inference query IDs overlap")
    if type(allow_text_overlap) is not bool:
        raise ValueError("allow_text_overlap must be a boolean")
    if not allow_text_overlap and _queries(query_texts).intersection(model["fitted_queries"]):
        raise ValueError("calibration and inference query texts overlap after normalization")
    predictions = {}
    for row in baseline:
        qid = row["id"]
        gains = predictions[qid] = {0: 0.0}
        n = len(row["ranking"])
        if n < 2:
            continue
        features = _features(query_texts[qid], row)
        x = [
            max(-5, min(5, (value - mean) / scale))
            for value, mean, scale in zip(features, model["mean"], model["scale"], strict=True)
        ]
        if model["format"] == _MLP_VERSION:
            x = [math.tanh(h["intercept"] + _dot(x, h["weights"])) for h in model["hidden"]]
        for depth, h in zip(model["depths"], model["heads"], strict=True):
            gain = h["intercept"] + _dot(x, h["weights"])
            gains[min(depth, n)] = max(-1.0, min(1.0, gain))
            if depth >= n:
                break
    return predictions


def _options(gains):
    if (
        not isinstance(gains, dict)
        or not 1 <= len(gains) <= _MAX_ACTIONS + 1
        or gains.get(0) != 0
        or any(type(d) is not int or (d != 0 and d < 2) for d in gains)
        or any(not _finite(y) or abs(y) > 1 for y in gains.values())
    ):
        raise ValueError("expected integer depths, gains in [-1, 1] and a zero-gain skip")
    # If a cheaper prefix is as good, this action can never improve the optimum.
    best = 0.0
    options = []
    for cost, gain in sorted(gains.items()):
        if gain > best:
            options.append((cost, gain))
            best = gain
    return options


def allocate(predictions: dict[str, dict], *, budget: int) -> dict[str, int]:
    """Maximize predicted total gain under a hard pair cap, using exact knapsack.

    States represent exact spend. Equal total gains favor the cheaper policy.
    Canonical query order makes ties independent of the input file order.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(predictions, dict) or not predictions:
        raise ValueError("expected nonempty predictions by query ID")
    result = {identifier(qid): 0 for qid in predictions}
    groups = []
    for qid in sorted(predictions):
        actions = [a for a in _options(predictions[qid]) if a[0] <= budget]
        if actions:
            groups.append((qid, actions))
    if sum(actions[-1][0] for _, actions in groups) <= budget:
        result.update({qid: actions[-1][0] for qid, actions in groups})
        return result
    unit = math.gcd(*(d for _, actions in groups for d, _ in actions))
    limit = budget // unit
    if (
        limit > _MAX_UNITS
        or len(groups) * (limit + 1) > _MAX_CELLS
        or sum(len(actions) for _, actions in groups) * (limit + 1) > _MAX_TRANSITIONS
    ):
        raise ValueError("budget DP too large, use smaller batches or fewer depths")
    values = [0.0]
    history = []
    for _, actions in groups:
        size = min(limit + 1, len(values) + actions[-1][0] // unit)
        next_values = values + [-math.inf] * (size - len(values))
        choices = bytearray(size)
        for index, (cost, gain) in enumerate(actions, 1):
            step = cost // unit
            for start in range(min(len(values), size - step)):
                candidate = values[start] + gain
                end = start + step
                if candidate > next_values[end]:
                    next_values[end] = candidate
                    choices[end] = index
        values = next_values
        history.append(choices)
    spend = values.index(max(values))
    for (qid, actions), choices in zip(reversed(groups), reversed(history), strict=True):
        index = choices[spend]
        if index:
            depth = actions[index - 1][0]
            result[qid] = depth
            spend -= depth // unit
    return result


def plan(
    model: dict,
    query_texts: Mapping[str, str],
    baseline: list[dict],
    *,
    budget: int,
    allow_text_overlap: bool = False,
) -> dict[str, int]:
    """Choose an affordable depth per query before seeing any reranker scores."""
    gains = predict(model, query_texts, baseline, allow_text_overlap=allow_text_overlap)
    return allocate(gains, budget=budget)


def _check_plan(baseline, plan):
    if not isinstance(plan, Mapping) or set(plan) != {r["id"] for r in baseline}:
        raise ValueError("plan must cover exactly the baseline query IDs")
    for row in baseline:
        depth = plan[row["id"]]
        if type(depth) is not int or (depth != 0 and not 2 <= depth <= len(row["ranking"])):
            raise ValueError(f"{row['id']}: invalid planned depth")


def _result(row, depth, values):
    ranking = _prefix(row["ranking"], values, depth)
    output = dict(id=row["id"], ranking=ranking, scored_pairs=depth)
    if not depth and "scores" in row:
        output["scores"] = row["scores"].copy()
    elif depth and depth == len(ranking):
        output["scores"] = [values[d] for d in ranking]
    return output


def replay(baseline: list[dict], scored: list[dict], plan: Mapping[str, int]) -> list[dict]:
    """Replay independent full-pool scores with no latency estimates."""
    validate_runs(baseline)
    _check_plan(baseline, plan)
    scores = _full_scores(baseline, scored)
    return [_result(row, plan[row["id"]], scores.get(row["id"], {})) for row in baseline]


def execute(
    corpus: Mapping[str, str],
    query_texts: Mapping[str, str],
    baseline: list[dict],
    scorer: Scorer,
    plan: Mapping[str, int],
    *,
    pack_size: int | None = None,
) -> list[dict]:
    """Score planned pairs. Packed mode shares calls, so omits per-query latency."""
    _check_batch(query_texts, baseline)
    _check_plan(baseline, plan)
    if not isinstance(corpus, Mapping) or not callable(scorer):
        raise ValueError("expected a corpus mapping and a callable scorer")
    if pack_size is not None and (type(pack_size) is not int or pack_size < 1):
        raise ValueError("pack_size must be a positive integer")
    for row in baseline:
        for doc in row["ranking"]:
            text = corpus.get(doc)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"missing document text for {doc!r}")
    if pack_size is not None:
        return _packed(corpus, query_texts, baseline, scorer, plan, pack_size)
    results = []
    for row in baseline:
        start = perf_counter()
        qid = row["id"]
        depth = plan[qid]
        values = {}
        if depth:
            docs = row["ranking"][:depth]
            pairs = [(query_texts[qid], corpus[doc]) for doc in docs]
            numbers = [_number(v, "reranker score") for v in scorer(pairs)]
            if len(numbers) != depth:
                raise ValueError(f"{qid}: expected one score per pair")
            values = dict(zip(docs, numbers, strict=True))
        result = _result(row, depth, values)
        result["rerank_ms"] = (perf_counter() - start) * 1000
        if "latency_ms" in row:
            result["latency_ms"] = row["latency_ms"] + result["rerank_ms"]
        results.append(result)
    return results


def _packed(corpus, query_texts, baseline, scorer, plan, size):
    """Bucket pairs by approximate text length to limit dynamic padding."""
    jobs = [(r["id"], d) for r in baseline for d in r["ranking"][: plan[r["id"]]]]
    jobs.sort(key=lambda p: len(query_texts[p[0]]) + len(corpus[p[1]]))
    lookup = {r["id"]: {} for r in baseline}
    for start in range(0, len(jobs), size):
        keys = jobs[start : start + size]
        pairs = [(query_texts[q], corpus[d]) for q, d in keys]
        values = [_number(v, "reranker score") for v in scorer(pairs)]
        if len(values) != len(keys):
            raise ValueError("packed scorer must return one score per pair")
        for (q, d), value in zip(keys, values, strict=True):
            lookup[q][d] = value
    return [_result(r, plan[r["id"]], lookup[r["id"]]) for r in baseline]
