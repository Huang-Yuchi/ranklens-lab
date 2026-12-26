"""Create a private, equal-pair-budget comparison for one prepared dataset."""

import argparse
import json
from pathlib import Path

from ranklens_lab import compare, read_jsonl, routing, write_jsonl
from ranklens_lab.data import texts, write_text
from ranklens_lab.output import save, summary
from ranklens_lab.report import render_viewer
from ranklens_lab.scalable import allocate_bounded


def run(dataset: Path, out: Path):
    if out.exists():
        raise ValueError("Choose a fresh output folder")
    dev = dataset / "dev"
    test = dataset / "test"
    model = routing.fit_router(
        *(read_jsonl(dev / f"{part}.jsonl") for part in ("queries", "bm25", "full"))
    )
    first = read_jsonl(test / "bm25.jsonl")
    queries = read_jsonl(test / "queries.jsonl")
    forecast = routing.predict(model, texts(queries, "query"), first)
    # Match actual fixed-depth spend. Short or empty pools can reduce it below 3N.
    fixed = {r["id"]: min(3, len(r["ranking"])) if len(r["ranking"]) > 1 else 0 for r in first}
    cap = sum(fixed.values())
    chosen = allocate_bounded(forecast, budget=cap)
    scored = read_jsonl(test / "full.jsonl")
    old = routing.replay(first, scored, fixed)
    new = routing.replay(first, scored, chosen.plan)
    result = compare(queries, old, new, k=10, seed=42, samples=2000)
    # Leave the corpus out by default. The report still contains questions and IDs.
    out.mkdir(parents=True, exist_ok=False)
    save(result, out)
    write_jsonl(out / "fixed.jsonl", old)
    write_jsonl(out / "routed.jsonl", new)
    write_text(out / "viewer.html", render_viewer())
    write_text(
        out / "budget.json",
        json.dumps(
            dict(
                queries=len(first),
                fixed_pairs=cap,
                routed_pairs=chosen.spent,
                forecast_sum=chosen.gain,
                upper_bound=chosen.upper_bound,
                max_forecast_regret=chosen.gap,
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(summary(run(args.dataset, args.out)))
    print(
        f"Drop {args.out / 'report.json'} into {args.out / 'viewer.html'}. Keep both files private."
    )
