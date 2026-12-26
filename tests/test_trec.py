"""Exercise the standalone converter from outside the checkout."""

import subprocess
import sys
from pathlib import Path

import pytest

from ranklens_lab import compare, read_jsonl

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "import_trec.py"
QRELS = "01 0 a 3\n02 0 b 1\n"
RUN = "02 Q0 b 1 2 test\n01 Q0 c 1 2 test\n01 Q0 a 2 1 test\n"


def invoke(folder, *flags, qrels=QRELS, candidate=RUN):
    (folder / "qrels").write_text(qrels, encoding="utf-8")
    (folder / "base").write_text(RUN, encoding="utf-8")
    (folder / "new").write_text(candidate, encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--qrels",
            "qrels",
            "--baseline",
            "base",
            "--candidate",
            "new",
            "--out",
            "result",
            *flags,
        ],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )


def test_trec_round_trip(tmp_path):
    (tmp_path / "q.tsv").write_text("01\t第一题\n02\tNext\n", encoding="utf-8-sig")
    # Input order and scores disagree with explicit ranks.
    candidate = "01 Q0 c 2 8 test\n01 Q0 a 1 2 test\n02 Q0 b 1 1 test\n"
    result = invoke(tmp_path, "--queries", "q.tsv", candidate=candidate)
    assert result.returncode == 0, result.stderr
    queries, base, new = [
        read_jsonl(tmp_path / "result" / f"{name}.jsonl")
        for name in ("queries", "baseline", "candidate")
    ]
    assert queries[0] == {"id": "01", "query": "第一题", "qrels": {"a": 3}}
    assert new[0]["ranking"] == ["a", "c"]
    assert compare(queries, base, new, samples=0)["counts"]["gained"] == 1
    assert invoke(tmp_path).returncode == 2
    assert read_jsonl(tmp_path / "result/candidate.jsonl") == new


def test_missing_is_opt_in(tmp_path):
    missing = "01 Q0 a 1 5 run\n"
    assert invoke(tmp_path, candidate=missing).returncode == 2
    assert not (tmp_path / "result").exists()
    result = invoke(tmp_path, "--allow-missing", candidate=missing)
    assert result.returncode == 0
    assert "baseline=0, candidate=1" in result.stdout
    assert read_jsonl(tmp_path / "result/candidate.jsonl")[1]["ranking"] == []
    assert read_jsonl(tmp_path / "result/queries.jsonl")[0]["query"] == "01"


@pytest.mark.parametrize(
    ("qrels", "candidate", "error"),
    [
        (QRELS + "01 0 a 0", RUN, "duplicate judgment"),
        ("01 0 a -1", RUN, "grade"),
        (QRELS, RUN + "01 Q0 x 2 0 test", "duplicate rank"),
        (QRELS, RUN + "01 Q0 a 3 0 test", "duplicate document"),
        (QRELS, RUN + "01 Q0 x 4 0 test", "without gaps"),
        (QRELS, RUN + "01 Q0 x 3 nan test", "finite score"),
        (QRELS, RUN + "09 Q0 x 1 1 test", "unknown query"),
        (QRELS, RUN + "01 Q0 x 3 0 other", "multiple run tags"),
    ],
)
def test_reject_malformed(tmp_path, qrels, candidate, error):
    result = invoke(tmp_path, qrels=qrels, candidate=candidate)
    assert result.returncode == 2 and error in result.stderr
    assert not (tmp_path / "result").exists()
