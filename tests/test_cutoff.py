"""Recalculate the cutoff ledger without access to the underlying query texts."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import pytest

from scripts import cutoff

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_bounded_greedy_and_ties():
    row = {"id": "one", "ranking": list("abcdef")}
    u = {"one": {0: 0.2, 2: 0.3, 3: 0.3, 5: 0.1, 6: 0.5}}
    assert cutoff.available(row) == [0, 2, 3, 5, 6]
    assert cutoff.greedy_k([row], u, 3) == 2
    assert cutoff.greedy_k([row], u, 10) == 10
    assert cutoff.available({"ranking": ["doc"]}) == [0]


def test_nonselectable_padding_and_short_lists():
    torch = pytest.importorskip("torch")
    rows = [
        {"ranking": []},
        {"ranking": ["a"]},
        {"ranking": ["a", "b", "c", "d"], "scores": [4.0, 3.0, 2.0, 1.0]},
    ]
    x, pad, valid = cutoff.masks(rows, 0.0, 1.0)
    model = cutoff.network().eval()
    with torch.no_grad():
        probs = model(x, pad, valid)
        assert torch.isfinite(probs).all()
        assert (probs[:2, 0] == 1.0).all()
        assert (probs[~valid] == 0.0).all()
        assert torch.allclose(probs.sum(-1), torch.ones(len(x)))
        x[pad] = 999
        assert torch.allclose(model(x, pad, valid), probs)


def test_report_only_uses_affordable_depths_and_recomputes():
    summary = json.loads((DOCS / "cutoff.json").read_text(encoding="utf8"))
    text = (DOCS / "cutoff.csv").read_text(encoding="utf8")
    assert hashlib.sha256(text.encode()).hexdigest() == summary["ledger_sha256"]
    reader = csv.DictReader(text.splitlines())
    table = defaultdict(list)
    for row in reader:
        table[row["dataset"]].append(row)
    assert set(table) == set(summary["datasets"])
    assert sum(map(len, table.values())) == 3677
    for name, rows in table.items():
        data = summary["datasets"][name]
        assert len(rows) == data["n"]
        for policy in reader.fieldnames[9:]:
            by_batch = defaultdict(list)
            values = []
            for r in rows:
                depth = int(r[policy])
                n = int(r["pool"])
                lookup = {(min(d, n) if n > 1 else 0): float(r[f"y{d}"]) for d in cutoff.DEPTHS}
                values.append(lookup[depth])
                by_batch[int(r["batch"])].append(depth)
            if not policy.startswith("free_"):
                assert all(sum(a) <= 3 * len(a) for a in by_batch.values())
            assert data["policies"][policy]["pairs"] == sum(map(sum, by_batch.values()))
            assert fmean(values) == pytest.approx(data["policies"][policy]["ndcg"], abs=1e-12)
        for key in ["choppy", "free_choppy"]:
            methods = [data["policies"][key + str(seed)] for seed in cutoff.SEEDS]
            for metric in ("pairs", "ndcg"):
                assert data["policies"][key][metric] == pytest.approx(
                    fmean(m[metric] for m in methods)
                )
        for pair, contrast in data["contrasts"].items():
            left, right = pair.split("-")
            assert contrast["delta"] == pytest.approx(
                data["policies"][left]["ndcg"] - data["policies"][right]["ndcg"]
            )
            assert 0 <= contrast["p_swap"] <= contrast["p_holm"] <= 1
