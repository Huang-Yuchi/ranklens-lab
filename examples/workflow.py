"""Run a tiny local training and held-out comparison from any working directory."""

from pathlib import Path

from ranklens_lab import compare, mine
from ranklens_lab.learning import load_scorer, train
from ranklens_lab.output import save, summary
from ranklens_lab.retrieval import rerank, search

# The documents are shared. Training and evaluation questions concern different topics.
corpus = {
    "py39": "Install the Python 3.9 runtime on Linux.",
    "py312": "Install the Python 3.12 runtime on Linux.",
    "old": "CUDA 11.8 安装包与环境配置",
    "new": "CUDA 12.1 安装包与环境配置",
    "keep": "Clear cached files without deleting weights.",
    "delete": "Delete weights and clear all cached files.",
}
train_labels = [
    {"id": "a", "query": "Install Python 3.12", "qrels": {"py312": 2, "py39": 0}},
    {"id": "b", "query": "Clear files without deleting weights", "qrels": {"keep": 3, "delete": 0}},
]
test_labels = [
    {"id": "c", "query": "CUDA 12.1 安装包", "qrels": {"new": 3, "old": 0}},
    {"id": "d", "query": "CUDA 11.8 环境", "qrels": {"new": 0, "old": 3}},
]


def main():
    out = Path("runs/workflow")
    train_queries = {item["id"]: item["query"] for item in train_labels}
    test_queries = {item["id"]: item["query"] for item in test_labels}
    pairs, queue = mine(train_labels, corpus, search(corpus, train_queries))
    print(f"{len(pairs)} judged pairs; {len(queue)} unreviewed results")
    model = out / "linear.json"
    train(pairs, model)
    baseline = search(corpus, test_queries)
    candidate = rerank(corpus, test_queries, baseline, load_scorer(model))
    report = compare(test_labels, baseline, candidate, k=1, corpus=corpus)
    save(report, out, corpus)
    print(summary(report))
    print(f"Open {out / 'index.html'}")


if __name__ == "__main__":
    main()
