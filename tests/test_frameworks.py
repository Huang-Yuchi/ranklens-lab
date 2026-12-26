"""Adapter contract tests and optional smoke tests of real framework objects."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ranklens_lab.frameworks import from_langchain, from_llamaindex, rerank_results

DOC = {"id": "x", "page_content": "相关文本", "metadata": {"doc_id": "parent", "slug": "abc"}}
OTHER = {"id": "y", "page_content": "Other"}
NODE = {"id_": "x", "text": "相关文本", "metadata": {"doc_id": "parent", "slug": "abc"}}
SCORED = {"node": NODE, "score": 0.7}


@pytest.mark.parametrize(
    "adapter, items",
    [
        (from_langchain, [DOC, OTHER]),
        (from_llamaindex, [SCORED, {"node": {"text": "Other", "id_": "y"}}]),
    ],
)
def test_order_and_empty(adapter, items):
    before = deepcopy(items)
    assert adapter("q", iter(items)) == (
        {"id": "q", "ranking": ["x", "y"]},
        {"x": "相关文本", "y": "Other"},
    )
    assert adapter("q", []) == ({"id": "q", "ranking": []}, {})
    assert items == before


@pytest.mark.parametrize("adapter,item", [(from_langchain, DOC), (from_llamaindex, SCORED)])
def test_id_resolution_and_duplicate_policy(adapter, item):
    assert adapter("q", [item], id_key="slug")[0]["ranking"] == ["abc"]
    assert adapter("q", [item], id_key=lambda doc: doc["metadata"]["doc_id"])[0]["ranking"] == [
        "parent"
    ]
    with pytest.raises(ValueError, match="metadata"):
        adapter("q", [item], id_key="missing")
    with pytest.raises(ValueError, match="duplicate"):
        adapter("q", [item, item])
    assert adapter("q", [item, item], deduplicate=True)[0]["ranking"] == ["x"]
    with pytest.raises(ValueError, match="requires scores"):
        adapter(
            "q", [DOC] if adapter is from_langchain else [{"node": NODE}], score_mode="similarity"
        )


def test_conflicting_duplicate_chunks_are_not_silently_merged():
    with pytest.raises(ValueError, match="conflicting text"):
        from_langchain("q", [DOC, {**DOC, "page_content": "Different"}], deduplicate=True)


def test_score_contract_and_document_wrappers():
    results = [(DOC, 0.1), {"document": OTHER, "score": 0.8}]
    assert "scores" not in from_langchain("q", results)[0]
    assert from_langchain("q", results, score_mode="distance")[0]["scores"] == [-0.1, -0.8]
    assert from_langchain("q", results[::-1], score_mode="similarity")[0]["scores"] == [0.8, 0.1]
    with pytest.raises(ValueError, match="descending"):
        from_langchain("q", results, score_mode="similarity")
    assert "scores" not in from_llamaindex("q", [SCORED], score_mode="discard")[0]


@pytest.mark.parametrize("score", [True, float("inf"), float("nan"), "4"])
def test_invalid_scores(score):
    with pytest.raises(ValueError, match="finite numeric"):
        from_llamaindex("q", [dict(SCORED, score=score)])


@pytest.mark.parametrize(
    "items",
    [
        DOC,
        None,
        [None],
        ["text"],
        [(DOC,)],
        [{"page_content": "abc"}],
        [{"id": " ", "page_content": "text"}],
        [{"id": "a", "page_content": " "}],
        [dict(DOC, metadata=["a"])],
    ],
)
def test_bad_results(items):
    with pytest.raises(ValueError):
        from_langchain("q", items)


def test_fallback_ids_and_missing_text():
    doc = {"metadata": {"doc_id": "001"}, "page_content": "X"}
    assert from_langchain("q", [doc])[0]["ranking"] == ["001"]
    node = {"metadata": {"id": "001"}, "text_resource": {"text": "X"}}
    assert from_llamaindex("q", [{"node": node}])[1] == {"001": "X"}
    with pytest.raises(ValueError, match="node"):
        from_llamaindex("q", [{}])


def test_rerank_original_objects():
    items = [
        SimpleNamespace(node=SimpleNamespace(**NODE), score=0.9),
        SimpleNamespace(node=SimpleNamespace(text="第二条", id_="y"), score=0.2),
    ]

    def scorer(pairs):
        assert pairs == [("ask", "相关文本"), ("ask", "第二条")]
        return [1, 2]

    out = rerank_results("ask", items, scorer, framework="llamaindex")
    assert out[0] is items[1] and out[1] is items[0] and out[0].score == 0.2
    assert rerank_results("ask", [], scorer, framework="langchain") == []
    assert rerank_results("ask", items, scorer, framework="llamaindex", margin=0.6) == items


def test_live_langchain():
    module = pytest.importorskip("langchain_core.documents")
    doc = module.Document(**DOC)
    expected = from_langchain("q", [(doc, 0.8)])
    assert expected == ({"id": "q", "ranking": ["x"], "scores": [0.8]}, {"x": "相关文本"})
    for saved in (doc.model_dump(), doc.to_json()):
        assert from_langchain("q", json.loads(json.dumps([[saved, 0.8]]))) == expected
    second = module.Document(**OTHER)
    actual = rerank_results("ask", [doc, second], lambda pairs: [0, 1], framework="langchain")
    assert actual[1] is doc and actual[1].metadata["slug"] == "abc"


def test_live_llamaindex():
    module = pytest.importorskip("llama_index.core.schema")
    result = module.NodeWithScore(node=module.TextNode(**NODE), score=0.7)
    expected = from_llamaindex("q", [result])
    assert expected == ({"id": "q", "ranking": ["x"], "scores": [0.7]}, {"x": "相关文本"})
    assert from_llamaindex("q", [json.loads(result.model_dump_json())]) == expected
    assert from_llamaindex("q", [result], id_key="slug")[0]["ranking"] == ["abc"]
