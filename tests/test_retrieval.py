"""Numerical contracts, candidate-set preservation and failure modes."""

import math
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ranklens_lab.data import validate_runs
from ranklens_lab.retrieval import fuse, rerank, search, tokenize

DOCS = {"b": "CUDA issue", "a": "学习率过大", "c": "small learning rate"}
QUESTIONS = {"q1": "学习率", "q2": "Cuda", "q3": "unseen"}
RUN = [
    {"id": "q1", "ranking": ["a", "b", "c"], "scores": [0.75, 0.5, 0.4], "latency_ms": 2.5},
    {"id": "q2", "ranking": ["b", "a"], "scores": [0.6, 0.5]},
    {"id": "q3", "ranking": [], "scores": []},
]


def test_tokenizer_preserves_boundaries():
    assert tokenize("ＰyTorch_2.5 学习率，低CUDA") == [
        "pytorch",
        "2",
        "5",
        "学",
        "习",
        "率",
        "学习",
        "习率",
        "低",
        "cuda",
    ]


@pytest.mark.parametrize("method", ["bm25", "tfidf", "rrf"])
def test_lexical_omits_unrelated_docs_and_preserves_query_order(method):
    rows = search(DOCS, QUESTIONS, method=method)
    validate_runs(rows, queries=QUESTIONS, corpus=DOCS)
    assert [r["id"] for r in rows] == list(QUESTIONS)
    assert [r["ranking"] for r in rows] == [["a"], ["b"], []]
    assert all(r["latency_ms"] >= 0 for r in rows)
    assert search({"a": "..."}, {"q": "word"}, method=method)[0]["ranking"] == []


def test_bm25_score_length_and_tie_break():
    corpus = {"c": "apple pear", "b": "apple", "a": "apple", "other": "pear pear"}
    row = search(corpus, {"q": "apple apple"})[0]
    assert row["ranking"] == ["a", "b", "c"]
    assert row["scores"][0] == pytest.approx(
        math.log(5 / 3.5) * 2.2 / (1 + 1.2 * (0.25 + 0.75 / 1.5))
    )
    assert search(corpus, {"q": "apple"}, depth=1)[0]["ranking"] == ["a"]


def test_tfidf_uses_sparse_cosine():
    query = {"q": "pear"}
    row = search({"a": "pear", "b": "apple pear"}, query, method="tfidf")[0]
    assert row["ranking"] == ["a", "b"]
    assert row["scores"] == pytest.approx([1, 1 / math.sqrt(1 + (1 + math.log(1.5)) ** 2)])


def test_fuse_joins_query_ids_and_combines_ranks():
    other = [
        {"id": "q3", "ranking": ["x"]},
        {"id": "q2", "ranking": []},
        {"id": "q1", "ranking": ["c", "b"]},
    ]
    rows = fuse([RUN, other], rrf_k=1, depth=2)
    assert rows[0] == {"id": "q1", "ranking": ["c", "b"], "scores": [0.75, 2 / 3]}
    assert rows[2]["ranking"] == ["x"]
    with pytest.raises(ValueError, match="identical"):
        fuse([RUN, other[:1]])
    with pytest.raises(ValueError, match="two runs"):
        fuse([RUN])


def test_dense_cosine_and_hybrid_rrf_from_vectors():
    vectors = {
        "doc_vectors": {"c": [-1, 0], "a": [1, 1], "b": [3, 0]},
        "query_vectors": {"q": [4, 0]},
    }
    query = {"q": "学习率"}
    row = search(DOCS, query, method="dense", **vectors)[0]
    assert row["ranking"] == ["b", "a", "c"]
    assert row["scores"] == pytest.approx([1, math.sqrt(0.5), -1])
    hybrid = search(DOCS, query, method="hybrid", depth=1, **vectors)[0]
    assert hybrid["ranking"] == ["a"]
    assert hybrid["scores"] == pytest.approx([1 / 61 + 1 / 62])


@pytest.mark.parametrize("bad", [[0, 0], [1], [math.inf, 1], [1, math.nan], [1, True], [], "ab"])
def test_invalid_embeddings(bad):
    with pytest.raises(ValueError):
        search(
            {"d": "x"},
            {"q": "x"},
            method="dense",
            doc_vectors={"d": [1, 0]},
            query_vectors={"q": bad},
        )


@pytest.mark.parametrize(
    "params",
    [
        {"method": "unsupported"},
        {"depth": 0},
        {"depth": True},
        {"rrf_k": 0},
        {"method": "dense"},
        {"method": "hybrid", "doc_vectors": {}},
        {"model": "unused"},
        {"method": "dense", "doc_vectors": {}, "query_vectors": {}},
        {"method": "dense", "model": "ambiguous", "doc_vectors": {}, "query_vectors": {}},
    ],
)
def test_reject_misconfigured_search(params):
    with pytest.raises(ValueError):
        search(DOCS, QUESTIONS, **params)


def test_requires_explicit_extra_for_new_embeddings(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="sentence-transformers"):
        search(DOCS, QUESTIONS, method="dense", model="never-download")


def test_dense_task_specific_encoder(monkeypatch):
    pytest.importorskip("numpy")

    class LocalEncoder:
        def __init__(self, model, device, trust_remote_code):
            assert (model, device, trust_remote_code) == ("local", "cpu", False)

        def encode_document(self, texts, **kwargs):
            assert texts == list(DOCS.values())
            return [[-1, 0], [1, 1], [2, 0]]

        def encode_query(self, texts, **kwargs):
            assert texts == ["q"]
            return [[1, 0]]

        def encode(self, texts):
            pytest.fail("Expected task-specific encoders")

    module = SimpleNamespace(SentenceTransformer=LocalEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    row = search(DOCS, {"id": "q"}, method="dense", model="local")[0]
    assert row["ranking"] == ["c", "a", "b"]
    assert row["scores"] == pytest.approx([1, math.sqrt(0.5), -1])


def test_rerank_prefix_and_stable_ties_preserve_input_and_account_for_cost():
    original = deepcopy(RUN)
    rows = rerank(DOCS, QUESTIONS, RUN, lambda pairs: [0, 1], depth=2)
    assert RUN == original
    validate_runs(rows, queries=QUESTIONS, corpus=DOCS)
    assert rows[0]["ranking"] == ["b", "a", "c"]
    assert "scores" not in rows[0]
    assert rows[0]["latency_ms"] == rows[0]["rerank_ms"] + 2.5
    assert "latency_ms" not in rows[1]
    assert rows[1]["scores"] == [1, 0]
    assert [r["scored_pairs"] for r in rows] == [2, 2, 0]
    ties = rerank(DOCS, QUESTIONS, RUN, lambda pairs: [0] * len(pairs))
    assert [r["ranking"] for r in ties] == [r["ranking"] for r in RUN]


def test_margin_skip_inclusive_and_scorer_arguments():
    calls = []

    def score(pairs):
        calls.extend(pairs)
        return [0, 1]

    rows = rerank(DOCS, QUESTIONS, RUN, score, margin=0.25)
    assert calls == [(QUESTIONS["q2"], DOCS["b"]), (QUESTIONS["q2"], DOCS["a"])]
    assert rows[0]["scores"] == RUN[0]["scores"]
    assert rows[1]["ranking"] == ["a", "b"]
    assert [r["scored_pairs"] for r in rows] == [0, 2, 0]
    skipped = rerank(DOCS, QUESTIONS, RUN, score, depth=1)
    assert all(r["scored_pairs"] == 0 for r in skipped)
    assert len(calls) == 2


@pytest.mark.parametrize("bad", [[1], [math.nan, 1, 2], [True, 1, 2]])
def test_bad_scorer_outputs(bad):
    with pytest.raises(ValueError):
        rerank(DOCS, QUESTIONS, RUN, lambda pairs: bad)


def test_gate_rejects_missing_scores():
    missing = deepcopy(RUN)
    del missing[1]["scores"]
    with pytest.raises(ValueError, match="scores"):
        rerank(DOCS, QUESTIONS, missing, lambda _: [], margin=0.01)
    with pytest.raises(ValueError, match="margin"):
        rerank(DOCS, QUESTIONS, RUN, lambda _: [], margin=-1)
