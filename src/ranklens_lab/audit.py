"""Release checks for overlapping query slices. Reports only contain aggregates."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .data import read_jsonl, write_text
from .metrics import _intervals, compare


def _labels(values):
    if not isinstance(values, (list, tuple)):
        raise ValueError("expected a list of slice names")
    for value in values:
        if (
            not isinstance(value, str)
            or not re.fullmatch(r"\w[\w.-]{0,63}", value)
            or value == "overall"
        ):
            raise ValueError("use a short slice name, e.g. zh-CN or payments, excluding overall")
    if len(values) != len(set(values)):
        raise ValueError("duplicate slice name")
    return values


def _loss_p(gains, losses):
    """Exact one-sided McNemar test, conditional on discordant Hit@1 outcomes."""
    n = gains + losses
    # P(Binomial(n, 1/2) <= gains). Sum the shorter tail using integer arithmetic.
    stop = min(gains, losses - 1)
    coefficient = 1
    total = 0
    for i in range(stop + 1):
        total += coefficient
        coefficient = coefficient * (n - i) // (i + 1)
    tail = total / (1 << n)
    return tail if gains < losses else 1 - tail


def _holm(rows):
    """Step-down family-wise correction, valid even when slices overlap."""
    eligible = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    adjusted = 0.0
    for i, row in enumerate(eligible):
        adjusted = max(adjusted, min(1.0, (len(eligible) - i) * row["p"]))
        row["holm_p"] = adjusted


def _aggregate(name, rows, min_size, samples, seed):
    judged = [r for r in rows if r["before"]]

    def hit(row, run):
        return bool(row[run] and row["qrels"].get(row[run][0], 0))

    gains = losses = 0
    for row in judged:
        before, after = hit(row, "baseline"), hit(row, "candidate")
        gains += after and not before
        losses += before and not after
    baseline = fmean(r["before"]["ndcg"] for r in judged) if judged else None
    candidate = fmean(r["after"]["ndcg"] for r in judged) if judged else None
    return dict(
        name=name,
        n=len(rows),
        judged=len(judged),
        baseline=baseline,
        candidate=candidate,
        delta=candidate - baseline if judged else None,
        ci95=_intervals(judged, samples, seed).get("ndcg"),
        gained1=gains,
        lost1=losses,
        p=_loss_p(gains, losses) if len(judged) >= min_size else None,
        holm_p=None,
    )


def audit(
    queries,
    baseline,
    candidate,
    *,
    k=10,
    samples=1000,
    seed=42,
    min_size=20,
    required=(),
    min_ndcg=None,
    max_drop=None,
    block_top1_regression=False,
):
    """Compare all aligned queries once, then check each eligible named slice.

    An unavailable or undersized required slice fails closed. Group membership is
    supplied on each query and independent of either run's results.
    """
    if type(min_size) is not int or min_size < 1:
        raise ValueError("min_size must be a positive integer")
    if type(seed) is not int or type(samples) is not int or samples < 0:
        raise ValueError("expected integer seed and nonnegative integer samples")
    if type(block_top1_regression) is not bool:
        raise ValueError("block_top1_regression must be a boolean")
    for value in (min_ndcg, max_drop):
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
            raise ValueError("min_ndcg and max_drop must be in [0, 1]")
    if max_drop is not None and samples < 1000:
        raise ValueError("max_drop requires at least 1000 bootstrap samples")
    required = sorted(_labels(required))
    rows = compare(queries, baseline, candidate, k=k, samples=0)["rows"]
    groups = defaultdict(list, {key: [] for key in required})
    untagged = 0
    for query, row in zip(queries, rows, strict=True):
        labels = _labels(query.get("slices", []))
        untagged += not labels
        for key in labels:
            groups[key].append(row)
    output = [_aggregate("overall", rows, min_size, samples, seed)]
    output.extend(_aggregate(key, groups[key], min_size, samples, seed) for key in sorted(groups))
    _holm(output)
    failures = []
    for r in output:
        name = r["name"]
        issues = []
        if r["judged"] < min_size:
            if name != "overall" and name not in required:
                r["status"] = "skipped"
                continue
            issues.append(f"need at least {min_size} queries with positives")
        else:
            if min_ndcg is not None and r["candidate"] < min_ndcg:
                issues.append(f"candidate nDCG below {min_ndcg}")
            if max_drop is not None and r["ci95"][0] < -max_drop:
                issues.append(f"lower nDCG bound below {-max_drop}")
            if block_top1_regression and r["holm_p"] <= 0.05:
                issues.append("Hit@1 regression after Holm correction")
        r["status"] = "fail" if issues else "ok"
        failures.extend(f"{name}: {issue}" for issue in issues)
    return dict(
        schema_version=1,
        k=k,
        samples=samples,
        seed=seed,
        untagged=untagged,
        policy=dict(
            min_size=min_size,
            required=required,
            min_ndcg=min_ndcg,
            max_drop=max_drop,
            block_top1_regression=block_top1_regression,
        ),
        slices=output,
        failures=failures,
    )


def summary(report):
    """Markdown for a GitHub Actions job summary, never containing raw query IDs."""
    k = report["k"]
    policy = report["policy"]
    gates = []
    if policy["min_ndcg"] is not None:
        gates.append(f"candidate nDCG ≥ {policy['min_ndcg']}")
    if policy["max_drop"] is not None:
        gates.append(f"lower bound ≥ {-policy['max_drop']}")
    if policy["block_top1_regression"]:
        gates.append("Hit@1 Holm p > 0.05")
    lines = [
        f"## RankLens Lab · {'Blocked' if report['failures'] else 'Checks passed'}",
        "",
        f"nDCG@{k} · {report['untagged']} untagged · {policy['min_size']} "
        "queries with positives required per checked slice",
        "",
        " · ".join(gates) if gates else "Only coverage checks are enabled.",
        "",
        "| Slice | Judged / total | Before | After | Change | Paired 95% CI "
        "| Gained / lost @1 | Holm p | Check |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["slices"]:
        ci, p = row["ci95"], row["holm_p"]
        metrics = (
            f"{row['baseline']:.4f} | {row['candidate']:.4f} | {row['delta']:+.4f}"
            if row["judged"]
            else "n/a | n/a | n/a"
        )
        bounds = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "n/a"
        adjusted = ("<0.0001" if p < 0.0001 else f"{p:.4f}") if p is not None else "n/a"
        lines.append(
            f"| `{row['name']}` | {row['judged']} / {row['n']} | {metrics} | {bounds} | "
            f"{row['gained1']} / {row['lost1']} | {adjusted} | {row['status']} |"
        )
    lines += [
        "",
        "Intervals are per slice. Holm p tests for a drop in Hit@1 within each eligible group.",
    ]
    if report["failures"]:
        lines.extend(["", *["- " + issue for issue in report["failures"]]])
    return "\n".join(lines) + "\n"


def _run(args):
    inputs = (args.queries, args.baseline, args.candidate)
    targets = (args.out / "audit.json", args.out / "summary.md")
    if {p.resolve() for p in targets} & {p.resolve() for p in inputs}:
        raise ValueError("audit output would overwrite an input")
    result = audit(
        *(read_jsonl(path) for path in inputs),
        k=args.k,
        samples=args.samples,
        seed=args.seed,
        min_size=args.min_size,
        required=args.require,
        min_ndcg=args.min_ndcg,
        max_drop=args.max_drop,
        block_top1_regression=args.block_top1_regression,
    )
    text = summary(result)
    write_text(targets[0], json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    write_text(targets[1], text)
    print(text, end="")
    return int(bool(result["failures"]))


def register(subparsers):
    description = "Check overlapping query slices for retrieval regressions"
    p = subparsers.add_parser("audit", help=description, description=description)
    p.set_defaults(func=_run)
    for name in ("queries", "baseline", "candidate"):
        p.add_argument(f"--{name}", type=Path, required=True, help=f"{name} JSONL")
    p.add_argument("--out", type=Path, default=Path("runs/audit"), help="aggregate reports")
    p.add_argument("-k", "--k", type=int, default=10, help="nDCG cutoff (default 10)")
    p.add_argument("--samples", type=int, default=1000, help="paired bootstrap draws, 0 disables")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-size", type=int, default=20, help="minimum eligible queries (default 20)")
    p.add_argument("--require", action="append", default=[], help="mandatory slice, repeatable")
    p.add_argument("--min-ndcg", type=float, help="minimum candidate nDCG per eligible slice")
    p.add_argument("--max-drop", type=float, help="allow nDCG interval lower bound down to -D")
    p.add_argument(
        "--block-top1-regression",
        action="store_true",
        help="block one-sided exact McNemar p <= 0.05 after Holm correction",
    )
