import argparse
import hashlib

import pytest

from ranklens_lab.data import read_jsonl, write_jsonl
from ranklens_lab.evidence import add_parser, build_chunks, span_coverage

TEXT = "👀查学习率，不用猜！"
SOURCES = [{"id": "notes", "text": TEXT}]
SPAN = {"source_id": "notes", "start": 2, "end": 5, "text": "学习率", "grade": 3}
QUERIES = [
    {"id": "q", "query": "查什么", "evidence": [SPAN]},
    {"id": "none", "query": "无答案", "evidence": []},
]


def test_overlapping_chunks_cover_codepoints():
    corpus, queries = build_chunks(SOURCES, QUERIES, size=6, overlap=4)
    assert [r["text"] for r in corpus] == [TEXT[:6], TEXT[2:8], TEXT[4:10]]
    assert corpus[0]["source_sha256"] == hashlib.sha256(TEXT.encode()).hexdigest()
    assert queries[0]["qrels"] == {"notes#0-6": 3, "notes#2-8": 3}
    assert queries[1]["qrels"] == {}
    runs = [{"id": "q", "ranking": ["notes#2-8"]}, {"id": "none", "ranking": []}]
    assert span_coverage(corpus, queries, runs, k=1) == {"q": 1.0}


def test_several_evidence_groups_count_once_and_respect_budget():
    second = {"source_id": "notes", "start": 8, "end": 10, "text": TEXT[8:10]}
    corpus, queries = build_chunks(
        SOURCES, [{**QUERIES[0], "evidence": [SPAN, second]}], size=6, overlap=4
    )
    runs = [{"id": "q", "ranking": [r["id"] for r in corpus]}]
    assert span_coverage(corpus, queries, runs, k=3) == {"q": 1}
    assert span_coverage(corpus, queries, runs, k=2) == {"q": 0.5}
    assert span_coverage(corpus, queries, runs, k=3, budget=12) == {"q": 0.5}
    assert span_coverage(corpus, queries, runs, k=3, budget=5) == {"q": 0}
    with pytest.raises(ValueError, match="positive"):
        span_coverage(corpus, queries, runs, k=3, budget=-1)
    queries[0]["qrels"].clear()
    with pytest.raises(ValueError, match="inconsistent"):
        span_coverage(corpus, queries, runs, k=1)


def test_no_unlabeled_extra_window_at_end():
    for size in (1, 3, 6, 16):
        for overlap in range(size):
            annotations = [
                dict(
                    id=str(i),
                    query="character",
                    evidence=[dict(source_id="notes", start=i, end=i + 1, text=c)],
                )
                for i, c in enumerate(TEXT)
            ]
            corpus, queries = build_chunks(SOURCES, annotations, size=size, overlap=overlap)
            assert all(row["end"] < len(TEXT) for row in corpus[:-1])
            for i, query in enumerate(queries):
                assert query["qrels"] == {
                    row["id"]: 1 for row in corpus if row["start"] <= i < row["end"]
                }


@pytest.mark.parametrize(
    "bad",
    [
        {"start": -1},
        {"start": 2.0},
        {"end": True},
        {"end": 90},
        {"source_id": "missing"},
        {"text": "changed"},
        {"grade": 0},
        {"grade": 4},
        {"source_sha256": "stale"},
    ],
)
def test_stale_or_malformed_evidence_raises(bad):
    with pytest.raises(ValueError):
        build_chunks(SOURCES, [{**QUERIES[0], "evidence": [{**SPAN, **bad}]}])


def test_lost_span_and_invalid_options():
    with pytest.raises(ValueError, match="no chunk covers"):
        build_chunks(SOURCES, QUERIES, size=4, overlap=0)
    with pytest.raises(ValueError, match="duplicate evidence"):
        build_chunks(SOURCES, [{**QUERIES[0], "evidence": [SPAN, SPAN]}])
    with pytest.raises(ValueError, match="overlap"):
        build_chunks(SOURCES, QUERIES, size=4, overlap=4)
    with pytest.raises(ValueError, match="evidence list"):
        build_chunks(SOURCES, [{"id": "q", "query": "q"}])


def test_command_writes_both_jsonls_and_does_not_overwrite_sources(tmp_path):
    src, labels = tmp_path / "corpus.jsonl", tmp_path / "labels.jsonl"
    write_jsonl(src, SOURCES)
    write_jsonl(labels, QUERIES)
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    out = tmp_path / "mapped"
    args = parser.parse_args(
        ["chunk", "--sources", str(src), "--evidence", str(labels), "--out", str(out)]
    )
    assert args.func(args) == 0
    assert read_jsonl(out / "corpus.jsonl")[0]["text"] == TEXT
    assert read_jsonl(out / "queries.jsonl")[0]["qrels"] == {"notes#0-10": 3}
    args.out = tmp_path
    with pytest.raises(ValueError, match="directory"):
        args.func(args)
