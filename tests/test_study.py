"""Recompute the published study from its text-free ledger, without rerunning the model."""

import csv
import json
import math
import runpy
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
# Corpus, original calibration split, untouched official test split.
SPLITS = {"nfcorpus": (3633, 324, 323), "scifact": (5183, 809, 300), "fiqa": (57638, 500, 648)}
ROUTES = {"fixed", "gap", "random", "learned"}
POLICIES = ROUTES | {"bm25", "full"}
ANCHOR = 3


def _study():
    source = (DOCS / "lab-data.js").read_text(encoding="utf-8").strip()
    prefix = "window.RANKLENS_STUDY = "
    assert source.startswith(prefix) and source.endswith(";")
    data = json.loads(source[len(prefix) : -1])
    assert data["anchor"] == ANCHOR
    assert data["samples"] == 2000 and data["seed"] == 42
    datasets = data["datasets"]
    assert Counter(d["id"] for d in datasets) == Counter(SPLITS.keys())
    return datasets


def test_timed_execution_matches_replay():
    timing = json.loads((DOCS / "timing.json").read_text(encoding="utf-8"))
    assert timing["batch_size"] == 10 and set(timing["datasets"]) == set(SPLITS)
    for data in _study():
        records = timing["datasets"][data["id"]]
        assert set(records) == {"full", "fixed", "learned"}
        for policy, run in records.items():
            (point,) = [
                p
                for p in data["points"]
                if p["policy"] == policy
                and (policy == "full" or p["budget"] == data["test"] * ANCHOR)
            ]
            assert run["pairs"] == point["pairs"]
            assert run["max_changed_rankings"] == 0
            assert len(run["seconds"]) == len(run["planning_ms"]) == 3
            assert all(
                0 <= ms < s * 1000 for ms, s in zip(run["planning_ms"], run["seconds"], strict=True)
            )
            _close(median(run["seconds"]), run["median_seconds"])


def _depths(point):
    depths = {int(d): count for d, count in point["depths"].items()}
    assert all(type(c) is int and c > 0 for c in depths.values())
    assert all(d == 0 or 2 <= d <= 10 for d in depths)
    return depths


def _close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12), (actual, expected)


def _interval(bounds):
    assert len(bounds) == 2 and -1 <= bounds[0] <= bounds[1] <= 1


def _same_summary(point, reference):
    for field in ("pairs", "depths", "ndcg", "hit1", "mrr", "gained", "lost", "ci"):
        assert point[field] == reference[field], (point["policy"], field)


def test_published_curves_are_complete_and_respect_their_pair_caps():
    for dataset in _study():
        docs, calibration, n = SPLITS[dataset["id"]]
        assert dataset["docs"] == docs and dataset["test"] == n
        assert dataset["dev"] + dataset["removed"] == calibration
        assert 0 < dataset["trainable"] <= dataset["dev"] <= calibration
        points = dataset["points"]
        expected = {(p, n * b) for p in ROUTES for b in range(11)}
        expected.update([("bm25", 0), ("full", n * 10)])
        by_key = {(p["policy"], p["budget"]): p for p in points}
        assert len(points) == len(by_key) and by_key.keys() == expected
        bm25, full = by_key["bm25", 0], by_key["full", n * 10]
        pool = _depths(full)
        for p in points:
            policy, cost, cap = p["policy"], p["pairs"], p["budget"]
            assert type(cap) is int and type(cost) is int
            depths = _depths(p)
            assert sum(depths.values()) == n
            assert sum(d * count for d, count in depths.items()) == cost
            assert 0 <= cost <= min(cap, full["pairs"])
            assert 0 <= p["hit1"] <= p["mrr"] <= 1 and 0 <= p["ndcg"] <= 1
            assert all(type(p[k]) is int and p[k] >= 0 for k in ("gained", "lost"))
            assert p["gained"] + p["lost"] <= n - depths.get(0, 0)
            _close((p["hit1"] - bm25["hit1"]) * n, p["gained"] - p["lost"])
            _interval(p["ci"])
            if policy == "fixed":
                depth = cap // n
                counts = Counter()
                for d, count in pool.items():
                    counts[min(depth, d) if depth >= 2 else 0] += count
                assert depths == counts
            if policy in ("gap", "random"):
                # Every query gets either its entire pool or no reranking.
                assert depths.keys() <= pool.keys() | {0}
                for d, count in pool.items():
                    if d:
                        assert depths.get(d, 0) <= count
                        if depths.get(d, 0) < count:
                            assert d > cap - cost
            if policy == "learned":
                assert depths.keys() <= {0, 2, 5, 10} | pool.keys()
            if cost == 0:
                _same_summary(p, bm25)
            if cost == full["pairs"]:
                _same_summary(p, full)


def _ledger():
    records = defaultdict(dict)
    with (DOCS / "paired.csv").open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        assert next(rows) == ["dataset", "row", "policy", "pairs", "ndcg10", "hit1", "mrr10"]
        for dataset, row, policy, pairs, ndcg, hit, mrr in rows:
            assert dataset in SPLITS and policy in POLICIES
            i, cost, hit = int(row), int(pairs), int(hit)
            ndcg, mrr = float(ndcg), float(mrr)
            assert 0 <= i < SPLITS[dataset][2] and i not in records[dataset, policy]
            assert cost == 0 or 2 <= cost <= 10
            assert hit in (0, 1) and hit == int(mrr == 1)
            assert mrr == 0 or mrr in (1 / rank for rank in range(1, 11))
            assert 0 <= ndcg <= 1 and (ndcg == 0) == (mrr == 0)
            records[dataset, policy][i] = (cost, ndcg, hit, mrr)
    assert records.keys() == {(name, p) for name in SPLITS for p in POLICIES}
    for (name, _), rows in records.items():
        assert len(rows) == SPLITS[name][2]
    return records


def test_recompute_every_anchor_policy_and_paired_contrast_from_csv():
    records = _ledger()
    for dataset in _study():
        name, n = dataset["id"], dataset["test"]
        base, full = records[name, "bm25"], records[name, "full"]
        learned = records[name, "learned"]
        assert dataset["contrasts"].keys() == POLICIES - {"learned"}
        anchor = {
            p["policy"]: p
            for p in dataset["points"]
            if p["policy"] in ("bm25", "full") or p["budget"] == ANCHOR * n
        }
        assert anchor.keys() == POLICIES
        for policy, p in anchor.items():
            rows = records[name, policy]
            for i, (depth, *result) in rows.items():
                available = full[i][0]
                assert depth <= available
                if depth == 0:
                    assert tuple(result) == base[i][1:]
                if depth == available:
                    assert tuple(result) == full[i][1:]
                if policy == "fixed":
                    assert depth == min(ANCHOR, available)
                if policy in ("random", "gap"):
                    assert depth in (0, available)
                if policy == "learned":
                    assert depth in {min(d, available) for d in (0, 2, 5, 10)}
            costs, ndcg, hit, mrr = zip(*rows.values(), strict=True)
            assert sum(costs) == p["pairs"] and Counter(costs) == _depths(p)
            _close(math.fsum(ndcg) / n, p["ndcg"])
            _close(sum(hit) / n, p["hit1"])
            _close(math.fsum(mrr) / n, p["mrr"])
            flips = Counter(rows[i][2] - base[i][2] for i in range(n))
            assert flips[1] == p["gained"] and flips[-1] == p["lost"]
            if policy != "learned":
                contrast = dataset["contrasts"][policy]
                paired = math.fsum(learned[i][1] - rows[i][1] for i in range(n)) / n
                _close(contrast["delta"], paired)
                _close(anchor["learned"]["ndcg"] - p["ndcg"], paired)
                _interval(contrast["ci"])
        assert dataset["contrasts"]["bm25"]["ci"] == anchor["learned"]["ci"]


def test_calibration_filter_excludes_duplicate_ids_and_normalized_queries():
    disjoint = runpy.run_path(str(ROOT / "scripts/prepare_study.py"))["disjoint"]
    test = [{"id": "q1", "query": "Straße   DATA"}, {"id": "q2", "query": "首位 命中"}]
    dev = [
        {"id": "a", "query": "data"},
        {"id": "q2", "query": "distinct words, repeated ID"},
        {"id": "b", "query": "  STRASSE\tｄａｔａ  "},
        {"id": "c", "query": "首位\u3000命中"},
        {"id": "d", "query": "首位 命中率"},
    ]
    original = deepcopy((dev, test))
    assert disjoint(dev, test) == [dev[0], dev[-1]]
    assert (dev, test) == original
