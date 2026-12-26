"""Command line entry point. Optional ML dependencies stay behind model commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, audit, demo, integrations, learning, neural, retrieval, routing
from .data import index_by_id, load_corpus, read_json, read_jsonl, texts, write_jsonl, write_text
from .metrics import compare, gate
from .output import save, summary
from .review import apply_reviews, hint_map, mine


def _compare(args):
    corpora = [load_corpus(p) for p in args.corpus or []]
    corpus = integrations.merge_corpora(*corpora) if corpora else None
    result = compare(
        read_jsonl(args.queries),
        read_jsonl(args.baseline),
        read_jsonl(args.candidate),
        corpus=corpus,
        k=args.k,
        samples=args.samples,
        seed=args.seed,
        hints=hint_map(read_jsonl(args.hints)) if args.hints else None,
    )
    minimum = {} if args.min_ndcg_delta is None else {"ndcg": args.min_ndcg_delta}
    result["failures"] = gate(
        result, max_lost=args.max_lost, min_delta=minimum, max_p95_ms=args.max_p95_ms
    )
    save(result, args.out, corpus)
    print(summary(result))
    print(f"Open {args.out / 'index.html'}")
    return 1 if result["failures"] else 0


def _demo(args):
    folder = args.out / "inputs"
    demo.fixture(folder)
    for name in ("corpus", "queries", "baseline", "candidate", "hints"):
        setattr(args, name, folder / f"{name}.jsonl")
    args.corpus = [args.corpus]
    return _compare(args)


def _viewer(args):
    from .report import render_viewer

    if args.output.suffix.lower() != ".html" or args.output.exists():
        raise ValueError("choose a new .html file for the local viewer")
    write_text(args.output, render_viewer())
    print(f"Open {args.output} and choose a report.json")


def _vectors(path):
    if not path:
        return None
    return {key: r.get("vector") for key, r in index_by_id(read_jsonl(path)).items()}


def _search(args):
    rows = retrieval.search(
        load_corpus(args.corpus),
        texts(read_jsonl(args.queries), "query"),
        method=args.method,
        depth=args.depth,
        model=args.model,
        device=args.device,
        batch_size=args.batch_size,
        doc_vectors=_vectors(args.doc_vectors),
        query_vectors=_vectors(args.query_vectors),
    )
    write_jsonl(args.output, rows)


def _sweep(args):
    from .budget import sweep

    rows = sweep(
        read_jsonl(args.queries),
        read_jsonl(args.baseline),
        read_jsonl(args.scored),
        depths=args.depths,
        margins=[None, *args.margins],
        k=args.k,
    )
    write_jsonl(args.output, rows)
    for row in rows:
        print(json.dumps(row))


def _fit_router(args):
    options = {name: getattr(args, name) for name in ("seed", "hidden", "epochs", "lr", "l2")}
    supplied = {key: value for key, value in options.items() if value is not None}
    if args.predictor == "mlp":
        if args.alpha is not None:
            raise ValueError("--alpha applies to ridge only. Use --l2 for the MLP.")
        from .mlp import fit_mlp

        fit = fit_mlp
    else:
        if supplied:
            raise ValueError("MLP parameters require --predictor mlp")
        fit = routing.fit_router
        if args.alpha is not None:
            supplied["alpha"] = args.alpha
    model = fit(
        read_jsonl(args.queries),
        read_jsonl(args.baseline),
        read_jsonl(args.scored),
        k=args.k,
        depths=args.depths,
        **supplied,
    )
    write_text(args.output, json.dumps(model, allow_nan=False, indent=2) + "\n")
    print(f"Fitted {model['depths']} on {model['n_train']} calibration queries")


def _aligned_lengths(path, baseline):
    rows = index_by_id(read_jsonl(path), "cost")
    if rows.keys() != {r["id"] for r in baseline}:
        raise ValueError("token length file must cover exactly the query IDs")
    lengths = {}
    for row in baseline:
        qid = row["id"]
        costs = rows[qid].get("lengths")
        if (
            rows[qid].get("ranking") != row["ranking"]
            or not isinstance(costs, list)
            or len(costs) != len(row["ranking"])
        ):
            raise ValueError(
                f"{qid}: token lengths and document IDs must align with the baseline ranking"
            )
        lengths[qid] = costs
    return lengths


def _route(args):
    if args.token_lengths and args.solver != "bounded":
        raise ValueError("--token-lengths requires --solver bounded")
    if bool(args.model) != bool(args.corpus):
        raise ValueError("use --corpus with --model only")
    if args.pack and (not args.model or args.batch_size < 1):
        raise ValueError("--pack requires --model and a positive --batch-size")
    queries = texts(read_jsonl(args.queries), "query")
    baseline = read_jsonl(args.baseline)
    model = read_json(args.router)
    estimates = routing.predict(model, queries, baseline)
    if args.solver == "bounded":
        from .costs import plan_tokens
        from .scalable import allocate_bounded

        if args.token_lengths:
            lengths = _aligned_lengths(args.token_lengths, baseline)
            allocation = plan_tokens(estimates, lengths, budget=args.budget)
        else:
            allocation = allocate_bounded(estimates, budget=args.budget)
        depths = allocation.plan
        print(
            json.dumps(
                {
                    "solver": "bounded",
                    "forecast_sum": allocation.gain,
                    "upper_bound": allocation.upper_bound,
                    "max_forecast_regret": allocation.gap,
                    "spent": allocation.spent,
                    "budget": args.budget,
                    "budget_unit": "tokens" if args.token_lengths else "pairs",
                },
                allow_nan=False,
            )
        )
    else:
        depths = routing.allocate(estimates, budget=args.budget)
    if args.plan_only:
        result = [dict(id=q, depth=d, predicted_delta=estimates[q][d]) for q, d in depths.items()]
    elif args.scored:
        result = routing.replay(baseline, read_jsonl(args.scored), depths)
    else:
        scorer = _scorer(args.model, args) if any(depths.values()) else lambda pairs: []
        result = routing.execute(
            load_corpus(args.corpus),
            queries,
            baseline,
            scorer,
            depths,
            pack_size=args.batch_size if args.pack else None,
        )
    write_jsonl(args.output, result)
    if args.token_lengths:
        print(
            f"Planned {sum(depths.values())} pairs across {len(depths)} queries under supplied token costs"
        )
    else:
        print(f"Allocated {sum(depths.values())}/{args.budget} pairs across {len(depths)} queries")


def _fuse(args):
    rows = retrieval.fuse([read_jsonl(f) for f in args.runs], depth=args.depth, rrf_k=args.rrf_k)
    write_jsonl(args.output, rows)


def _scorer(model, args):
    path = Path(model)
    if path.is_file() or path.suffix == ".json":
        return learning.load_scorer(path)
    return neural.load_scorer(model, device=args.device, batch_size=args.batch_size)


def _rerank(args):
    rows = retrieval.rerank(
        load_corpus(args.corpus),
        texts(read_jsonl(args.queries), "query"),
        read_jsonl(args.run),
        _scorer(args.model, args),
        depth=args.depth,
        margin=args.margin,
    )
    write_jsonl(args.output, rows)
    print(f"{sum(row['scored_pairs'] for row in rows)} pairs scored for {len(rows)} queries")


def _apply(args):
    if args.output.resolve() == args.queries.resolve():
        raise ValueError("use a new --output file to keep the original judgments")
    rows = apply_reviews(
        read_jsonl(args.queries),
        load_corpus(args.corpus),
        read_jsonl(args.reviews),
        replace=args.replace,
    )
    write_jsonl(args.output, rows)


def _mine(args):
    pairs, queue = mine(
        read_jsonl(args.queries),
        load_corpus(args.corpus),
        read_jsonl(args.run),
        limit=args.limit,
        allow_unjudged=args.allow_unjudged,
        hints=hint_map(read_jsonl(args.hints)) if args.hints else None,
    )
    write_jsonl(args.out / "pairs.jsonl", pairs)
    write_jsonl(args.out / "queue.jsonl", queue)
    print(
        f"{len(pairs)} training pairs ({sum(p['source'] == 'weak' for p in pairs)} weak), "
        f"{len(queue)} items for review"
    )
    if not pairs:
        print("No pairs. Review unjudged results and provide explicit negatives (grade 0).")


def _train(args):
    kw = {"seed": args.seed, "teacher_weight": args.teacher_weight, "temperature": args.temperature}
    if args.epochs is not None:
        kw["epochs"] = args.epochs
    if args.learning_rate is not None:
        kw["learning_rate"] = args.learning_rate
    if args.teacher:
        kw["teacher"] = _scorer(args.teacher, args)
    pairs = read_jsonl(args.pairs)
    if args.base_model:
        result = neural.train(
            pairs,
            args.output,
            base_model=args.base_model,
            batch_size=args.batch_size,
            device=args.device,
            max_length=args.max_length,
            **kw,
        )
    else:
        result = learning.train(pairs, args.output, **kw)
    print(json.dumps(result, ensure_ascii=False))


def _shared(p, *, corpus=True, run=False, output=True):
    p.add_argument("--queries", type=Path, required=True, help="JSONL queries with string IDs")
    p.add_argument(
        "--corpus",
        type=Path,
        required=corpus,
        action="store" if corpus else "append",
        help="JSONL documents (id, text)" if corpus else "repeat to merge multiple corpus files",
    )
    if run:
        p.add_argument("--run", type=Path, required=True, help="retrieved ranking JSONL")
    if output:
        p.add_argument("--output", type=Path, required=True, help="destination JSONL file")


def _evaluation(p):
    p.add_argument("--out", type=Path, default=Path("runs/report"), help="report directory")
    p.add_argument("-k", "--k", type=int, default=1, help="evaluation cutoff (default 1)")
    p.add_argument("--samples", type=int, default=1000, help="paired bootstrap draws; 0 disables")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-lost", type=int, help="fail above N lost hits at k")
    p.add_argument("--min-ndcg-delta", type=float, help="fail below signed nDCG change")
    p.add_argument("--max-p95-ms", type=float, help="fail on missing or slow candidate latency")


def parser():
    root = argparse.ArgumentParser(
        prog="ranklens-lab",
        description="Compare retrieval runs, review evidence, train and deploy a reranker locally.",
    )
    root.add_argument("--version", action="version", version=__version__)
    subs = root.add_subparsers(required=True)

    def command(name, func, description):
        p = subs.add_parser(name, help=description, description=description)
        p.set_defaults(func=func)
        return p

    p = command("demo", _demo, "Generate a bilingual fixture and review report")
    _evaluation(p)
    p = command("viewer", _viewer, "Save the standalone offline report viewer")
    p.add_argument("--output", type=Path, default=Path("runs/viewer.html"), help="new HTML file")
    integrations.add_parser(subs)
    audit.register(subs)
    p = command("fit-router", _fit_router, "Fit prefix gain predictors on calibration labels")
    p.add_argument("--queries", type=Path, required=True, help="labeled calibration queries")
    p.add_argument("--baseline", type=Path, required=True, help="first-stage scores")
    p.add_argument("--scored", type=Path, required=True, help="complete cross-encoder scores")
    p.add_argument("--depths", nargs="+", type=int, default=[2, 5, 10])
    p.add_argument("--predictor", choices=("ridge", "mlp"), default="ridge")
    p.add_argument("--alpha", type=float, help="ridge penalty (default 20)")
    mlp = p.add_argument_group("MLP training only, requires ranklens-lab[router]")
    mlp.add_argument("--seed", type=int, help="initialization seed (42)")
    mlp.add_argument("--hidden", type=int, help="hidden units (16)")
    mlp.add_argument("--epochs", type=int, help="full-batch Adam steps (120)")
    mlp.add_argument("--lr", type=float, help="learning rate (0.01)")
    mlp.add_argument("--l2", type=float, help="weight penalty (0.001)")
    p.add_argument("-k", "--k", type=int, default=10, help="nDCG target cutoff")
    p.add_argument("--output", type=Path, required=True, help="router JSON")
    p = command("route", _route, "Allocate one hard scoring budget across a batch of queries")
    p.add_argument("--router", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True, help="JSONL id and query only")
    p.add_argument("--baseline", type=Path, required=True, help="first-stage rankings with scores")
    p.add_argument(
        "--budget",
        type=int,
        required=True,
        help="maximum pairs, or supplied tokens with --token-lengths",
    )
    p.add_argument(
        "--token-lengths",
        type=Path,
        help="aligned JSONL (id, ranking, lengths) for --solver bounded",
    )
    p.add_argument(
        "--solver",
        choices=("exact", "bounded"),
        default="exact",
        help="exact DP (default) or a scalable plan with a bound on forecast regret",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true", help="write depths without reranking")
    mode.add_argument("--scored", type=Path, help="replay complete independent scores")
    mode.add_argument("--model", help="score selected prefixes using a model, requires --corpus")
    p.add_argument("--corpus", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--pack", action="store_true", help="batch pairs across queries by text length")
    p.add_argument("--output", type=Path, required=True, help="run or plan JSONL")
    p = command("compare", _compare, "Evaluate two complete runs on identical queries")
    _shared(p, corpus=False, output=False)
    _evaluation(p)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--hints", type=Path, help="possible positives JSONL (id, doc_id), never scored")

    p = command("search", _search, "Rank a corpus, with optional dense vectors")
    _shared(p)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--method", choices=retrieval.METHODS, default="bm25")
    p.add_argument("--model", help="sentence-transformers path or ID for dense/hybrid")
    p.add_argument("--doc-vectors", type=Path, help="JSONL (id, vector)")
    p.add_argument("--query-vectors", type=Path, help="JSONL (id, vector)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)

    p = command("sweep", _sweep, "Replay depth and margin budgets on fully scored candidates")
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--scored", type=Path, required=True)
    p.add_argument("--depths", nargs="+", type=int, default=[5, 10])
    p.add_argument("--margins", nargs="+", type=float, default=[])
    p.add_argument("-k", "--k", type=int, default=10)
    p.add_argument("--output", type=Path, required=True)

    p = command("fuse", _fuse, "Reciprocal rank fusion for two or more aligned runs")
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--output", type=Path, required=True)

    p = command("review", _apply, "Apply reviewed grades to a new query file")
    _shared(p)
    p.add_argument("--reviews", type=Path, required=True)
    p.add_argument("--replace", action="store_true", help="allow conflicts with existing grades")

    p = command("mine", _mine, "Mine pairs.jsonl and queue.jsonl from a training split")
    _shared(p, run=True, output=False)
    p.add_argument("--hints", type=Path, help="withhold suspected positives")
    p.add_argument("--limit", type=int, default=3, help="maximum pairs per query")
    p.add_argument("--allow-unjudged", action="store_true", help="opt into noisy weak negatives")
    p.add_argument("--out", type=Path, required=True)

    p = command("train", _train, "Fit a portable pairwise model or tune a Transformer")
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="JSON file or fresh neural directory")
    p.add_argument("--base-model", help="enable neural mode with this base path or Hub ID")
    p.add_argument("--epochs", type=int, help="default 20 for linear, 1 for neural")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--teacher", help="optional teacher JSON, checkpoint path or Hub ID")
    p.add_argument("--teacher-weight", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=4)

    p = command("rerank", _rerank, "Rerank a prefix, optionally skipping high-margin queries")
    _shared(p, run=True)
    p.add_argument("--model", required=True, help="linear JSON file or neural directory/Hub ID")
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--margin", type=float, help="skip if original top-two score gap >= margin")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    from . import evidence

    evidence.add_parser(subs)
    return root


def _protect_inputs(args):
    """Never overwrite user inputs, even through an output directory alias."""
    inputs = set()
    for name, value in vars(args).items():
        if name in {"out", "output"}:
            continue
        if isinstance(value, Path) or (name in {"model", "teacher", "base_model"} and value):
            inputs.add(Path(value).resolve())
        if isinstance(value, list):
            inputs.update(p.resolve() for p in value if isinstance(p, Path))
    inputs.update(path.resolve() for path in getattr(args, "runs", []))
    targets = []
    if hasattr(args, "output"):
        targets.append(args.output)
    if args.func is _mine:
        targets.extend(args.out / name for name in ("pairs.jsonl", "queue.jsonl"))
    if args.func is _compare:
        targets.extend(args.out / name for name in ("summary.md", "report.json", "index.html"))
    for target in targets:
        if target.resolve() in inputs:
            raise ValueError(f"output would overwrite an input: {target}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        _protect_inputs(args)
        return args.func(args) or 0
    except (ValueError, OSError, ImportError, RuntimeError, OverflowError) as exc:
        print(f"ranklens-lab: {exc}", file=sys.stderr)
        return 2
