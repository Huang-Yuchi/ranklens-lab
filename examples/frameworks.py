"""Compare two synthetic runs captured from real LangChain and LlamaIndex objects."""

from pathlib import Path

from langchain_core.documents import Document
from llama_index.core.schema import NodeWithScore, TextNode

from ranklens_lab import compare, write_jsonl
from ranklens_lab.frameworks import from_langchain, from_llamaindex, rerank_results
from ranklens_lab.output import save


def main():
    out = Path("runs/frameworks")
    query = "Which guide covers CUDA 12.1?"
    questions = [{"id": "q1", "query": query, "qrels": {"a": 0, "b": 3}}]
    documents = [
        Document(id="a", page_content="CUDA 11.8 guide"),
        Document(id="b", page_content="CUDA 12.1 guide"),
    ]
    nodes = [
        NodeWithScore(node=TextNode(id_=doc.id, text=doc.page_content), score=score)
        for doc, score in zip(reversed(documents), (0.9, 0.5), strict=True)
    ]

    baseline, corpus = from_langchain("q1", documents)
    candidate, docs = from_llamaindex("q1", nodes)
    if docs != corpus:
        raise ValueError("Both example retrievers must share the corpus")
    report = compare(questions, [baseline], [candidate], corpus=corpus, k=1)
    save(report, out, corpus)
    write_jsonl(out / "baseline.jsonl", [baseline])
    write_jsonl(out / "candidate.jsonl", [candidate])
    write_jsonl(out / "queries.jsonl", questions)
    write_jsonl(out / "corpus.jsonl", ({"id": d, "text": t} for d, t in corpus.items()))
    print(f"Open {out / 'index.html'}")

    # Replace this illustrative rule with learning.load_scorer(path) for a trained ranker.
    def version_match(pairs):
        return [float("12.1" in passage) for _, passage in pairs]

    ranked = rerank_results(query, documents, version_match, framework="langchain")
    print("First document after reranking:", ranked[0].page_content)


if __name__ == "__main__":
    main()
