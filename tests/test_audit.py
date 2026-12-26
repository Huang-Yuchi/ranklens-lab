"""Regression tests for release decisions on overlapping query groups."""

import argparse
import json
import math
import runpy
import sys
from pathlib import Path

import pytest

from ranklens_lab.audit import audit, register, summary
from ranklens_lab.cli import main
from ranklens_lab.data import write_jsonl
from ranklens_lab.metrics import compare


def runs(n=30, losses=12):
    queries, baseline, candidate = [], [], []
    for i in range(n):
        key = f"private-q{i}"
        good, bad = ["private-hit", "private-miss"], ["private-miss", "private-hit"]
        label = "payments" if i < losses else "search"
        queries.append(
            dict(id=key, query="private text", qrels={"private-hit": 1}, slices=["zh", label])
        )
        baseline.append(dict(id=key, ranking=good if i < losses else bad))
        candidate.append(dict(id=key, ranking=bad if i < losses else good))
    return queries, baseline, candidate[::-1]


def by_name(report):
    return {row["name"]: row for row in report["slices"]}


def test_improved_average_masks_top_one_regression():
    q, b, c = runs()
    report = audit(q, b, c, k=2, min_size=10, block_top1_regression=True)
    rows = by_name(report)
    assert list(rows) == ["overall", "payments", "search", "zh"]
    assert rows["overall"]["delta"] > 0
    assert rows["overall"]["delta"] == rows["zh"]["delta"]
    assert rows["overall"]["ci95"] == compare(q, b, c, k=2)["ci95"]["ndcg"]
    pay = rows["payments"]
    assert pay["lost1"] == 12 and pay["gained1"] == 0
    assert pay["delta"] == pytest.approx(1 / math.log2(3) - 1)
    assert pay["p"] == 1 / 4096 and pay["holm_p"] == 4 / 4096
    assert rows["search"]["p"] == 1
    assert [r["name"] for r in rows.values() if r["status"] == "fail"] == ["payments"]
    assert len(report["failures"]) == 1
    assert "payments" in report["failures"][0]
    assert "private" not in json.dumps(report) + summary(report)


def test_exact_tails_and_holm_step_down():
    # Six losses and no gains have p=1/64. Four tests prevent a false alarm.
    r = audit(*runs(12, 6), min_size=6, block_top1_regression=True, samples=0)
    assert by_name(r)["payments"]["holm_p"] == 4 / 64
    assert not r["failures"]
    q, b, c = runs(5, 4)
    for query in q:
        query["slices"] = ["all", "duplicate"]
    rows = by_name(audit(q, b, c, min_size=1))
    assert {row["p"] for row in rows.values()} == {6 / 32}
    assert {row["holm_p"] for row in rows.values()} == {18 / 32}
    assert by_name(audit(q, c, b, min_size=1))["overall"]["p"] == 31 / 32
    assert by_name(audit(q, b, b, min_size=1))["overall"]["p"] == 1


def test_quality_floor_and_uncertain_difference_are_separate():
    q, b, c = runs(20, 10)
    for query in q:
        query["slices"] = ["中文"]
    report = audit(q, b, c, max_drop=0.05)
    assert by_name(report)["中文"]["delta"] == 0
    assert by_name(report)["中文"]["status"] == "fail"
    assert not audit(q, b, b, max_drop=0)["failures"]
    assert audit(q, b, b, min_ndcg=0.9)["failures"]


def test_required_coverage_is_based_on_judged_queries():
    q, b, c = runs(30, 12)
    q[0]["qrels"] = {}
    q[1]["qrels"] = {"private-hit": 0}
    q[-1].pop("slices")
    r = audit(q, b, c, min_size=11, required=["payments", "de"])
    rows = by_name(r)
    assert rows["overall"]["judged"] == 28
    assert rows["payments"]["n"] == 12 and rows["payments"]["judged"] == 10
    assert rows["payments"]["status"] == rows["de"]["status"] == "fail"
    assert rows["de"]["delta"] is None
    assert r["untagged"] == 1
    r = audit(q, b, c, min_size=11)
    assert by_name(r)["payments"]["status"] == "skipped"
    assert not r["failures"]
    assert len(audit(q, b, c, min_size=31)["failures"]) == 1
    for row in q:
        row["qrels"] = {}
    r = audit(q, b, c)
    assert r["failures"] and "n/a" in summary(r)


@pytest.mark.parametrize("tags", ["foo", None, ["a", "a"], ["overall"], ["a|b"], ["\n"], [1]])
def test_reject_invalid_slice_labels(tags):
    q, b, c = runs()
    q[0]["slices"] = tags
    with pytest.raises(ValueError, match="slice"):
        audit(q, b, c)


@pytest.mark.parametrize(
    "opts",
    [
        {"samples": 0, "max_drop": 0.02},
        {"samples": -1},
        {"min_size": 0},
        {"required": "zh"},
        {"min_ndcg": float("nan")},
        {"max_drop": -0.5},
        {"min_ndcg": 1.2},
        {"max_drop": True},
    ],
)
def test_reject_invalid_gate_config(opts):
    with pytest.raises(ValueError):
        audit(*runs(), **opts)


def test_command_writes_private_aggregate_before_returning_failure(tmp_path, capsys):
    parser = argparse.ArgumentParser()
    register(parser.add_subparsers(required=True))
    argv = ["audit", "--out", str(tmp_path), "--min-size", "10"]
    for kind, data in zip(["queries", "baseline", "candidate"], runs(), strict=True):
        path = tmp_path / (kind + ".jsonl")
        write_jsonl(path, data)
        argv.extend(["--" + kind, str(path)])
    args = parser.parse_args(argv + ["--require", "zh", "--block-top1-regression"])
    assert args.func(args) == 1
    text = (tmp_path / "summary.md").read_text(encoding="utf8")
    assert "payments" in text and "private" not in text
    assert "private" not in capsys.readouterr().out
    assert json.loads((tmp_path / "audit.json").read_text(encoding="utf8"))["failures"]
    assert not (tmp_path / "report.json").exists()
    coverage = parser.parse_args(argv)
    assert coverage.func(coverage) == 0
    assert "Only coverage" in capsys.readouterr().out
    write_jsonl(tmp_path / "summary.md", runs()[0])
    args.queries = tmp_path / "summary.md"
    with pytest.raises(ValueError, match="overwrite"):
        args.func(args)


def test_release_example_via_installed_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    example = Path(__file__).resolve().parents[1] / "examples" / "audit.py"
    monkeypatch.setattr(sys, "argv", [str(example)])
    runpy.run_path(str(example), run_name="__main__")
    base = (
        "audit --queries runs/audit-example/queries.jsonl "
        "--baseline runs/audit-example/old.jsonl --candidate runs/audit-example/new.jsonl "
        "--require payments"
    ).split()
    assert main([*base, "--block-top1-regression"]) == 1
    rows = by_name(json.loads(Path("runs/audit/audit.json").read_text(encoding="utf8")))
    assert rows["overall"]["gained1"] == 31 and rows["overall"]["lost1"] == 16
    assert rows["payments"]["holm_p"] == 5 * 14 / 8192
    assert main([*base, "--samples", "0"]) == 0
    assert main([*base, "--samples", "0", "--max-drop", "0.05"]) == 2


def test_study_audit_keeps_ids_separate_and_only_prints_aggregates(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    example = Path(__file__).resolve().parents[1] / "examples" / "audit.py"
    monkeypatch.setattr(sys, "argv", [str(example), "--study-root", str(tmp_path)])
    for dataset in ["nfcorpus", "scifact", "fiqa"]:
        for key, split in zip(["queries", "bm25", "full"], runs(), strict=True):
            write_jsonl(tmp_path / dataset / "test" / (key + ".jsonl"), split)
    runpy.run_path(str(example), run_name="__main__")
    text = capsys.readouterr().out
    assert "90 / 90" in text and "nfcorpus" in text and "private" not in text
    assert not (tmp_path / "runs").exists()


def test_empty_rankings_count_as_misses_while_missing_rows_are_invalid():
    q, b, c = runs(10, 10)
    c[0]["ranking"] = []
    assert by_name(audit(q, b, c, min_size=1))["payments"]["lost1"] == 10
    with pytest.raises(ValueError, match="mismatch"):
        audit(q, b, c[1:])
