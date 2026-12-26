"""Public CLI contracts, including all four input shapes and a paired comparison."""

import json

import pytest

from ranklens_lab import read_jsonl, write_jsonl
from ranklens_lab.cli import main
from ranklens_lab.integrations import collect, merge_corpora


@pytest.mark.parametrize(
    ("source", "payload"),
    [
        ("langchain", [[{"page_content": "缓存", "metadata": {"doc_id": "a"}}, 0.8]]),
        ("llamaindex", [{"node": {"id_": "a", "text": "缓存"}, "score": 0.8}]),
        ("dify", {"records": [{"segment": {"id": "a", "content": "缓存"}, "score": 0.8}]}),
        (
            "ragflow",
            {"code": 0, "data": {"chunks": [{"id": "a", "content": "缓存", "similarity": 0.8}]}},
        ),
    ],
)
def test_single_and_batch(source, payload, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(payload, indent=2), encoding="utf8")
    command = ["import-run", "--source", source, "--input"]
    assert main([*command, "raw.json", "--query-id", "q1", "--out", "single"]) == 0
    assert read_jsonl("single/run.jsonl") == [dict(id="q1", ranking=["a"], scores=[0.8])]
    write_jsonl(
        "batch.jsonl",
        [dict(id=q, payload=payload, latency_ms=4, private_field="hidden") for q in ("q1", "q2")],
    )
    assert main([*command, "batch.jsonl", "--out", "batch"]) == 0
    assert read_jsonl("batch/corpus.jsonl") == [{"id": "a", "text": "缓存"}]
    assert read_jsonl("batch/run.jsonl") == [
        dict(id=q, ranking=["a"], scores=[0.8], latency_ms=4) for q in ("q1", "q2")
    ]
    assert main([*command, "batch.jsonl", "--out", "batch"]) == 2


def test_no_partial_export(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [
        dict(id=str(i), payload=[dict(id="a", page_content=text)])
        for i, text in enumerate(["A", "B"])
    ]
    write_jsonl("bad.jsonl", rows)
    assert main("import-run --source langchain --input bad.jsonl --out partial".split()) == 2
    assert not (tmp_path / "partial").exists()
    with pytest.raises(ValueError, match="duplicate"):
        collect("langchain", [rows[0], rows[0]])
    with pytest.raises(ValueError, match="conflicting"):
        merge_corpora({"a": "A"}, {"a": "B"})
    with pytest.raises(ValueError, match="latency"):
        collect("langchain", [dict(rows[0], latency_ms=-4)])
    with pytest.raises(ValueError, match="payload"):
        collect("ragflow", [{"id": "q1"}])
    with pytest.raises(ValueError, match="LangChain"):
        collect("dify", rows, score_mode="distance")


def test_joint_corpus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_jsonl(
        "old.jsonl",
        [{"id": "q", "payload": {"records": [{"segment": {"id": "bad", "content": "A"}}]}}],
    )
    write_jsonl(
        "new.jsonl",
        [{"id": "q", "payload": {"code": 0, "data": {"chunks": [{"id": "good", "content": "B"}]}}}],
    )
    write_jsonl("questions.jsonl", [dict(id="q", query="B", qrels={"good": 2})])
    for source, name in (("dify", "old"), ("ragflow", "new")):
        assert main(f"import-run --source {source} --input {name}.jsonl --out {name}".split()) == 0
    cmd = "compare --queries questions.jsonl --baseline old/run.jsonl --candidate new/run.jsonl --corpus old/corpus.jsonl --corpus new/corpus.jsonl --out report".split()
    assert main(cmd) == 0
    assert (
        json.loads((tmp_path / "report/report.json").read_text(encoding="utf8"))["counts"]["gained"]
        == 1
    )
