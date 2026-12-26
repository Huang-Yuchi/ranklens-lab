# RankLens Lab

**Find the queries your new retriever broke. Review them before training on them.**

**[Try the live demo](https://huang-yuchi.github.io/ranklens-lab/?lang=en)** · [简体中文](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/README.zh-CN.md) · [Benchmark](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/benchmark.md) · [Download](https://github.com/Huang-Yuchi/ranklens-lab/releases/latest) · [Contributing](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/CONTRIBUTING.md)

[![PyPI](https://img.shields.io/pypi/v/ranklens-lab.svg)](https://pypi.org/project/ranklens-lab/) [![CI](https://github.com/Huang-Yuchi/ranklens-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Huang-Yuchi/ranklens-lab/actions/workflows/ci.yml)

A local toolkit for search and RAG teams. Compare two ranked runs, examine the
actual passages behind each change, and turn reviewed decisions into pairwise
training data. The core runs on Python 3.10+ with **zero runtime dependencies**.
No API key, notebook, database or web server required.

**Using LangChain, LlamaIndex, Dify or RAGFlow?** [Import your first run](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/integrations.md)
from live Python objects or saved responses. No framework dependency is required
for local JSON imports.

[Why can a reranker hurt retrieval?](https://huang-yuchi.github.io/ranklens-lab/reranking.html)
Follow the 33 gains and 30 losses hidden behind a one-point improvement in
Hit@1. The article includes charts, reproducible code and an English abstract.

![Comparison of two retrieval runs with query-level evidence and a possible missing label](https://raw.githubusercontent.com/Huang-Yuchi/ranklens-lab/main/docs/report.png)

**Try a blind review** · [Grade three passages](https://huang-yuchi.github.io/ranklens-lab/?lang=en#review)
before revealing which one each system ranked first. To work offline, download the repository ZIP, extract it and open
[`docs/index.html`](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/index.html) locally. The sample uses synthetic inputs.
GitHub's file viewer shows the source. Run the commands below to use your own data.

## Quick install

Use Python 3.10 or newer in a virtual environment. The package and command
are called `ranklens-lab`. In Python, use `import ranklens_lab`. The similarly
named PyPI project `ranklens` is unrelated.

### Install from [PyPI](https://pypi.org/project/ranklens-lab/)

```sh
python -m pip install ranklens-lab
ranklens-lab --version
ranklens-lab demo --out runs/demo
```

Open **`runs/demo/index.html`** locally. The nine handcrafted queries include
**4 gained** and **2 lost** first-place hits. You can check the same counts
in `runs/demo/summary.md`. If the command is outside your PATH, run
`python -m ranklens_lab demo --out runs/demo`.

### Install from source

To work on the code, clone the repository and run `python -m pip install .`
in the directory containing `pyproject.toml`. The scripts in
[examples](https://github.com/Huang-Yuchi/ranklens-lab/tree/main/examples)
also run from that directory.

### Explore the demo

1. Click **Lost**. The query about learning rate moved to a different passage.
   Its top result may also be relevant. The query about deleting weights
   points to an explicitly irrelevant passage.
2. Open **Blind review** to grade shuffled passages. Export decisions before
   closing. Use `?lang=zh#review` for a Chinese blind pass.
3. Change the judgments in a new file and compare again. Keep evaluation and
   training queries separate. [Follow the walkthrough](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/format.md).

A single average hides both types of failure. In one [SciFact experiment](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/benchmark.md),
reranking ten results fixed **33** first-place misses but lost **30** existing
hits. A selective policy scored 770 instead of 3,000 pairs. These results
depend on the corpus, model and score scale.

## Use your own retriever

Export UTF-8 JSON Lines with string IDs and one object per line. Minimal example

```jsonl
{"id":"q1","query":"Clear the cache without removing weights","qrels":{"keep":3,"wipe":0}}
```

A baseline and a candidate run each supply one ranking per query, for example
`{"id":"q1","ranking":["wipe","keep"]}` and `{"id":"q1","ranking":["keep","wipe"]}`.
An optional corpus provides `{"id":"keep","text":"Clear only temporary files."}`
and matching rows for every other document.

```sh
ranklens-lab compare --queries queries.jsonl --baseline old.jsonl --candidate new.jsonl --corpus corpus.jsonl -k 5 --out runs/audit
```

This writes a self-contained review page, machine-readable `report.json` and a
`summary.md` suitable for CI. **Keep generated reports private** if they contain
sensitive questions or text. The browser processes grades locally.

Already have a TREC run? [Import TREC](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/trec.md). For existing minBERT or
LabPilot logs, see [project adapters](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/import.md).

## Python in six lines

```python
from ranklens_lab import compare

questions = [{"id": "q1", "query": "reset password", "qrels": {"faq": 2}}]
before = [{"id": "q1", "ranking": ["pricing", "faq"]}]
after = [{"id": "q1", "ranking": ["faq", "pricing"]}]
result = compare(questions, before, after, k=1)
print(result["counts"]["gained"])  # 1
```

From the repository root, run `python examples/workflow.py` to mine reviewed negatives, train a small
CPU model, reload it, rerank a separate set of queries and generate a report.

## Choose your starting point

| Task | Command | Guide |
| --- | --- | --- |
| Import LangChain, LlamaIndex, Dify or RAGFlow | `import-run` | [Adapters and CLI](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/integrations.md) |
| Compare rankings or block a regression in CI | `compare` | [Metrics, files and exit codes](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/format.md) |
| Review disputed results | `review` | [Blind review](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/review.md) |
| Change chunk sizes without relabeling every passage | `chunk` | [Evidence spans](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/evidence.md) |
| Run BM25, TF-IDF, cosine, hybrid retrieval or fusion | `search`, `fuse` | [Retrieval](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/retrieval.md) |
| Create pairs and a separate human review queue | `mine` | [Data workflow](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/format.md) |
| Train a CPU ranker, cross-encoder or distilled student | `train` | [Training](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/training.md) |
| Skip expensive scoring on strong baseline hits | `rerank`, `sweep` | [Budget experiments](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/benchmark.md) |

For a pretrained embedding model install `python -m pip install "ranklens-lab[dense]"`.
For Transformer training install `python -m pip install "ranklens-lab[neural]"`. Both paths
can use local checkpoints. Providing a Hub ID can download model files.
Bring precomputed vectors for a dependency-free dense baseline.

### Scope

RankLens Lab evaluates retrieval and ranking. It cannot establish whether a
generated answer is true or whether a missing document exists elsewhere in
your knowledge base. Its reference retrievers hold the corpus in memory.
For large indexes, keep your existing search service and export rankings.

[MIT](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/LICENSE) for this repository's original code and examples. External
models and datasets have their own terms. [Release notes](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/CHANGELOG.md).
