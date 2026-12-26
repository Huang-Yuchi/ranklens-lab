"""Allocate prefix depths with a hard cap on additive per-candidate work."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate

from .routing import _options
from .scalable import BoundedPlan, allocate_bounded


def plan_tokens(
    predictions: dict[str, dict], lengths: dict[str, list[int]], *, budget: int
) -> BoundedPlan:
    """Plan with measured, unpadded pair lengths in first-stage document order.

    Each list contains positive integer costs, one per candidate. Extra tail
    candidates beyond all predicted depths are allowed. The result's plan
    contains prefix depths. Spent and price use tokens and gain per token
    respectively. Other additive, positive integer costs also work.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(predictions, dict) or not predictions:
        raise ValueError("expected nonempty predictions by query ID")
    if not isinstance(lengths, dict) or lengths.keys() != predictions.keys():
        raise ValueError("lengths must cover exactly the prediction query IDs")

    priced, depths = {}, {}
    for q, gains in predictions.items():
        _options(gains)  # Validate depth keys before indexing cumulative costs.
        costs = lengths[q]
        if not isinstance(costs, list) or any(type(n) is not int or n <= 0 for n in costs):
            raise ValueError(f"{q}: expected a list of positive integer pair lengths")
        if max(gains) > len(costs):
            raise ValueError(f"{q}: missing lengths for a predicted prefix")
        # Positive increments give every available depth a unique cumulative cost.
        cumulative = list(accumulate(costs, initial=0))
        depths[q] = {cumulative[d]: d for d in gains}
        priced[q] = {cost: gains[d] for cost, d in depths[q].items()}

    result = allocate_bounded(priced, budget=budget)
    return replace(result, plan={q: depths[q][cost] for q, cost in result.plan.items()})
