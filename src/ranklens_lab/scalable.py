"""Hard-budget allocation with an additive bound on predicted regret.

We solve the continuous relaxation, round down its single fractional step
and improve that integer plan locally. All comparisons and certificates
use the exact ratios of the supplied scores, including binary64 gains.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .data import identifier
from .routing import _options


@dataclass(frozen=True)
class BoundedPlan:
    """Sum of selected gains, LP upper bound, pair count and regret bound.

    The gap is computed before conversion to floats. The bound and gap round
    upward. The fractional step's price is given in gain per pair.
    """

    plan: dict[str, int]
    gain: float
    upper_bound: float
    spent: int
    gap: float
    price: float


@dataclass(slots=True)
class _Step:
    query: str
    depth: int
    cost: int
    rise: int

    def __lt__(self, other):
        # Descending exact slopes. Stable sorting resolves ties by query ID.
        return self.rise * other.cost > other.rise * self.cost


def _ceil_float(numerator, denominator):
    value = numerator / denominator
    n, d = value.as_integer_ratio()
    if n * denominator < numerator * d:
        return math.nextafter(value, math.inf)
    return value


def _envelope(qid, actions):
    """Concave envelope of the nondominated (cost, integer gain) points."""
    points = [(0, 0)]
    for depth, gain in actions:
        while len(points) >= 2:
            a, x = points[-2]
            b, y = points[-1]
            if (y - x) * (depth - b) > (gain - y) * (b - a):
                break
            points.pop()
        points.append((depth, gain))
    for (a, x), (b, y) in zip(points[:-1], points[1:], strict=True):
        yield _Step(qid, b, b - a, y - x)


def _repair(plan, actions, steps, pivot, left):
    """Reoptimize a small neighborhood including actions below the hull."""
    window = sorted({s.query for s in steps[max(0, pivot - 16) : pivot + 16]})
    cap = left + sum(plan[q] for q in window)
    # Keep both time and memory bounded even for untrusted integer depths.
    if cap <= 256:
        states = {0: (0, ())}
        for q in window:
            new = {}
            for used, (total, choices) in states.items():
                for d, y in [(0, 0), *actions[q]]:
                    cost = used + d
                    if cost > cap:
                        break
                    if cost not in new or new[cost][0] < total + y:
                        new[cost] = (total + y, (*choices, d))
            states = new
        spent = max(states, key=lambda c: (states[c][0], -c))
        old = sum(y for q in window for d, y in actions[q] if d == plan[q])
        # Preserve the original query-ID tie break if repair changes nothing.
        if states[spent][0] > old or spent < cap - left:
            plan.update(zip(window, states[spent][1], strict=True))
            left = cap - spent
    if left:
        # One final scan can recover an affordable upgrade outside the window.
        best = (0, 0)
        upgrade = None
        for q, options in actions.items():
            current = plan[q]
            before = 0
            for d, y in options:
                if d == current:
                    before = y
                if d > current + left:
                    break
                if d > current and (y - before, current - d) > best:
                    best = (y - before, current - d)
                    upgrade = q, d
        if upgrade is not None:
            q, d = upgrade
            plan[q] = d


def allocate_bounded(predictions: dict[str, dict], *, budget: int) -> BoundedPlan:
    """Allocate at most budget pairs without a DP table proportional to budget.

    Use the same input as routing.allocate. Remove individually unaffordable
    choices before relaxation. The certificate concerns the sum of predicted
    gains only. It cannot bound prediction errors on unseen judgments.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(predictions, dict) or not predictions:
        raise ValueError("expected nonempty predictions by query ID")

    plan = {q: 0 for q in sorted(map(identifier, predictions))}
    actions = {}
    scale = 1
    for q in plan:
        options = [(d, y) for d, y in _options(predictions[q]) if d <= budget]
        if options:
            actions[q] = options
            for _, y in options:
                scale = max(scale, y.as_integer_ratio()[1])

    # Binary denominators are powers of two. Scale once to integer units,
    # avoiding both rounded slope ties and accumulated summation error.
    steps = []
    for q, options in actions.items():
        scaled = []
        for d, y in options:
            num, den = y.as_integer_ratio()
            scaled.append((d, num * (scale // den)))
        actions[q] = scaled
        steps.extend(_envelope(q, scaled))
    steps.sort()

    left, value = budget, 0
    price_num, price_den = 0, 1
    for index, step in enumerate(steps):
        if step.cost > left:
            price_num, price_den = step.rise, step.cost
            if left:
                _repair(plan, actions, steps, index, left)
            break
        plan[step.query] = step.depth
        value += step.rise
        left -= step.cost

    # At the cutoff slope lambda all chosen endpoints maximize gain - lambda*cost.
    # Filling the remaining budget fractionally reaches the matching dual value.
    upper = value * price_den + price_num * left
    gain = sum(y for q, options in actions.items() for d, y in options if d == plan[q])
    return BoundedPlan(
        plan=plan,
        gain=gain / scale,
        upper_bound=_ceil_float(upper, scale * price_den),
        spent=sum(plan.values()),
        gap=_ceil_float(upper - gain * price_den, scale * price_den),
        price=price_num / (scale * price_den),
    )
