import json

from ranklens_lab import read_jsonl
from ranklens_lab.cli import main


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["demo", "--out", "run", "--max-lost", "0"]) == 1
    assert (tmp_path / "run/index.html").is_file()
    assert json.loads((tmp_path / "run/report.json").read_text(encoding="utf8"))["failures"]
    monkeypatch.chdir(tmp_path / "run/inputs")

    def ok(command):
        assert main(command.split()) == 0

    inputs = " --corpus corpus.jsonl --queries queries.jsonl"
    ok("review --reviews reviews.jsonl --output revised.jsonl" + inputs)
    ok("search --output bm.jsonl" + inputs)
    ok("search --output tf.jsonl --method tfidf" + inputs)
    ok("fuse --runs tf.jsonl bm.jsonl --output both.jsonl")
    ok("mine --run candidate.jsonl --out mined --hints hints.jsonl" + inputs)
    assert len(read_jsonl("mined/pairs.jsonl")) == 8
    ok("train --pairs mined/pairs.jsonl --output cpu.json")
    ok("train --pairs mined/pairs.jsonl --output student.json --teacher cpu.json")
    ok("rerank --run both.jsonl --model student.json --output new.jsonl --depth 2" + inputs)
    ok("compare --baseline both.jsonl --candidate new.jsonl --out compared --samples 0" + inputs)
    assert read_jsonl("new.jsonl")
    assert main(("review --reviews reviews.jsonl --output reviews.jsonl" + inputs).split()) == 2
    assert len(read_jsonl("reviews.jsonl")) == 1
    assert main(["train", "--pairs", "unknown", "--output", "cpu.json"]) == 2
