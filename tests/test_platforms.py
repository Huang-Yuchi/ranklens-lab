"""Offline contract checks with synthetic Dify and RAGFlow payloads."""

from copy import deepcopy

import pytest

from ranklens_lab.platforms import from_dify, from_ragflow


def page(*chunks):
    return {"code": 0, "data": {"chunks": list(chunks), "total": 10, "doc_aggs": []}}


def test_internal_dify_uses_segments_from_same_document():
    payload = {
        "query": {"content": "never copy the original query"},
        "records": [
            {
                "score": 0.9,
                "segment": {
                    "id": "a",
                    "document_id": "p",
                    "content": "甲",
                    "created_by": "private",
                },
                "child_chunks": [{"id": "unranked", "content": "not in run"}],
            },
            {"score": 0, "segment": {"id": "b", "document_id": "p", "content": "乙"}},
        ],
    }
    original = deepcopy(payload)
    assert from_dify("q1", payload) == (
        {"id": "q1", "ranking": ["a", "b"], "scores": [0.9, 0.0]},
        {"a": "甲", "b": "乙"},
    )
    assert payload == original


def test_dify_external_needs_a_stable_key():
    hit = {"content": "body", "metadata": {"source": {"passage": "ref"}, "token": "private"}}
    with pytest.raises(ValueError, match="chunk ID"):
        from_dify("q", {"records": [hit]})
    assert from_dify("q", {"records": [hit]}, id_key="metadata.source.passage") == (
        {"id": "q", "ranking": ["ref"]},
        {"ref": "body"},
    )


@pytest.mark.parametrize(
    "envelope",
    [
        lambda rows: {"result": rows},
        lambda rows: {"outputs": {"result": rows}, "status": "succeeded"},
        lambda rows: {"data": {"status": "succeeded", "outputs": {"result": rows}}},
    ],
)
def test_dify_workflow_result(envelope):
    hit = {"content": "ok", "metadata": {"segment_id": "s", "document_id": "d", "score": 0.4}}
    assert from_dify("q", envelope([hit])) == (
        {"id": "q", "ranking": ["s"], "scores": [0.4]},
        {"s": "ok"},
    )


def test_dify_chat_retriever_resources():
    resources = [{"content": "passage", "segment_id": "a", "document_id": "d", "score": 0.6}]
    payload = {"answer": "private", "metadata": {"retriever_resources": resources}}
    assert from_dify("q", payload) == (
        {"id": "q", "ranking": ["a"], "scores": [0.6]},
        {"a": "passage"},
    )


def test_ragflow_pagination_excludes_metadata_and_components():
    a = {"id": "a", "content": "A", "document_id": "d", "similarity": 0.7, "vector_similarity": 0.2}
    b = {"id": "b", "content": "B", "document_id": "d", "similarity": 0.6, "vector_similarity": 0.9}
    assert from_ragflow("q", [page(a), page(b)]) == (
        {"id": "q", "ranking": ["a", "b"], "scores": [0.7, 0.6]},
        {"a": "A", "b": "B"},
    )
    with pytest.raises(ValueError, match="duplicate"):
        from_ragflow("q", page(a, b), id_key="document_id")
    with pytest.raises(ValueError, match="duplicate"):
        from_ragflow("q", [page(a), page(a)])


@pytest.mark.parametrize("second", [None, 0.8])
def test_rank_precedes_partial_or_out_of_order_scores(second):
    hits = [
        {"id": "a", "content": "A", "similarity": 0.2},
        {"id": "b", "content": "B", "similarity": second},
    ]
    assert from_ragflow("q", page(*hits))[0] == {"id": "q", "ranking": ["a", "b"]}


@pytest.mark.parametrize("score", [True, "0.3", float("nan"), float("inf"), 10**500])
def test_scores_must_be_finite_numbers(score):
    with pytest.raises(ValueError, match="score"):
        from_ragflow("q", page({"id": "x", "content": "X", "similarity": score}))


@pytest.mark.parametrize(
    "fn, payload",
    [
        (from_dify, {"code": "failed", "records": [], "message": "sensitive"}),
        (from_dify, {"data": {"status": "failed", "outputs": {"result": []}}}),
        (from_dify, {"result": None}),
        (from_dify, {"records": [{"segment": {"id": "a", "content": " "}}]}),
        (from_dify, {"records": [{"content": "X", "document_id": "parent"}]}),
        (from_dify, {"records": [{"segment": None, "content": "X", "id": "parent"}]}),
        (from_dify, {"records": [None]}),
        (from_ragflow, {"code": 102, "message": "sensitive", "data": {"chunks": []}}),
        (from_ragflow, {"code": False, "data": {"chunks": []}}),
        (from_ragflow, {"data": {"chunks": []}}),
        (from_ragflow, [page(), {"code": 500}]),
        (from_ragflow, []),
        (from_ragflow, page({"document_id": "p", "content": "text"})),
    ],
)
def test_errors_are_never_silent_misses(fn, payload):
    with pytest.raises(ValueError) as err:
        fn("q", payload)
    assert "sensitive" not in str(err.value)


@pytest.mark.parametrize("fn,payload", [(from_ragflow, page()), (from_dify, {"records": []})])
def test_empty_run_and_id_validation(fn, payload):
    assert fn("q", payload) == ({"id": "q", "ranking": []}, {})
    with pytest.raises(ValueError, match="query ID"):
        fn(" ", payload)
    with pytest.raises(ValueError, match="id_key"):
        fn("q", payload, id_key="a..b")
