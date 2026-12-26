"""Portable output bundle and concise CI logs."""

import json
from pathlib import Path

from .data import write_text
from .metrics import METRICS
from .report import render_html


def summary(result):
    lines = [
        f"RankLens Lab | {len(result['rows'])} queries | k={result['k']}",
        "",
        "| Metric | Baseline | Candidate | Change | Paired 95% CI |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in (*METRICS, "false_return_rate", "p50_ms", "p95_ms", "mean_pairs"):
        if not any(name in result[v] for v in ("baseline", "candidate")):
            continue
        b, c = (
            f"{result[v][name]:.4f}" if name in result[v] else "n/a"
            for v in ("baseline", "candidate")
        )
        diff = f"{result['delta'][name]:+.4f}" if name in result["delta"] else "n/a"
        interval = result["ci95"].get(name)
        bounds = f"[{interval[0]:+.4f}, {interval[1]:+.4f}]" if interval else "-"
        lines.append(f"| {name} | {b} | {c} | {diff} | {bounds} |")
    lines.extend(["", " / ".join(f"{s}: {v}" for s, v in result["counts"].items())])
    if result.get("failures"):
        lines.extend(["", "**Gate failed**", *["- " + f for f in result["failures"]]])
    return "\n".join(lines) + "\n"


def save(result: dict, out: Path, corpus=None):
    """Write aggregate Markdown, per-query JSON, and a private offline review page."""
    out = Path(out)
    page = render_html(result, corpus)
    write_text(out / "summary.md", summary(result))
    write_text(
        out / "report.json",
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
    )
    write_text(out / "index.html", page)
