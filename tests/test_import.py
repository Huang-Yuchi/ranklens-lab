"""Small, invented records for the optional standalone study adapters."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/import_project.py"


def _run(source, project, out, *, check=True):
    return subprocess.run(
        [sys.executable, str(SCRIPT), source, "--project", str(project), "--out", str(out)],
        capture_output=True,
        check=check,
    )


def _read(out, name):
    text = (out / f"{name}.jsonl").read_text(encoding="utf8")
    return [json.loads(s) for s in text.splitlines()]


def test_quora_order_and_symmetric_hints(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    columns = "sentence1\tsentence2\tis_duplicate\n"
    (data / "quora-dev.csv").write_text(
        columns + "排除\tskipped\t0\n A  \tY\t1\nB\tY\t0\nC\tZ\t1\n", encoding="utf8"
    )
    (data / "quora-train.csv").write_text(columns + "z\tA\t1\na\tz\t1\na\ty\t1\n", encoding="utf8")
    path = tmp_path / "results/upgrade/ranking/quora.jsonl"
    path.parent.mkdir(parents=True)
    row = dict(query="a", original=[0, 1], after=[1, 0], gold=[0], corpus_size=2)
    path.write_text(json.dumps(row), encoding="utf8")
    out = tmp_path / "export"
    _run("quora", tmp_path, out)
    assert _read(out, "corpus") == [{"id": "0", "text": "y"}, {"id": "1", "text": "z"}]
    assert _read(out, "queries") == [{"id": "q1", "query": "a", "qrels": {"0": 1}}]
    assert _read(out, "candidate")[0]["ranking"] == ["1", "0"]
    assert _read(out, "hints") == [{"id": "q1", "doc_id": "1"}]
    assert _run("quora", tmp_path, out, check=False).returncode != 0
    row["gold"] = [1]
    path.write_text(json.dumps(row), encoding="utf8")
    failed = _run("quora", tmp_path, tmp_path / "bad", check=False)
    assert failed.returncode != 0 and b"mismatched dev labels" in failed.stderr


def test_labpilot_deduplicates_without_padding(tmp_path):
    data = tmp_path / "data/knowledge"
    data.mkdir(parents=True)
    for key in ("a", "b"):
        (data / f"{key}.md").write_text(
            f"# Title\nDoc-ID: {key}\nSource: https://example.org\n正文", encoding="utf8"
        )
    path = tmp_path / "artifacts/algorithms/dev_bge/retrieval.jsonl"
    path.parent.mkdir(parents=True)
    bge = dict(query="示例", expected="b", method="bge", top5=["b", "b", "a"])
    rrf = dict(bge, method="rrf", top5=["a", "a"])
    path.write_text("\n".join(map(json.dumps, [bge, rrf, bge, rrf])), encoding="utf8")
    out = tmp_path / "export"
    _run("labpilot", tmp_path, out)
    assert _read(out, "baseline") == [{"id": "q1", "ranking": ["b", "a"]}]
    assert _read(out, "candidate") == [{"id": "q1", "ranking": ["a"]}]
    assert _read(out, "hints") == []
    assert _read(out, "corpus")[0]["text"] == "# Title\n正文"
    path.write_text(json.dumps(bge), encoding="utf8")
    failed = _run("labpilot", tmp_path, tmp_path / "bad", check=False)
    assert failed.returncode != 0 and b"identical queries" in failed.stderr
