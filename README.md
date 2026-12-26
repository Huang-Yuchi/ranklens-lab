# RankLens Lab

**Budget your RAG reranker. Find the queries it broke.** Allocate model work across
a batch of search requests, replay decisions against judgments and trace a
regression down to the passage that changed rank.

[**Compare 50 experiments**](https://huang-yuchi.github.io/ranklens-lab/comparison.html?lang=en) · [Benchmark dashboard](https://huang-yuchi.github.io/ranklens-lab/results.html?lang=en) · [Open a report](https://huang-yuchi.github.io/ranklens-lab/viewer.html?lang=en) · [Budget lab](https://huang-yuchi.github.io/ranklens-lab/lab.html?lang=en) · [Quick install](#quick-install) · [简体中文](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/README.zh-CN.md)

[![PyPI](https://img.shields.io/pypi/v/ranklens-lab.svg)](https://pypi.org/project/ranklens-lab/) [![CI](https://github.com/Huang-Yuchi/ranklens-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Huang-Yuchi/ranklens-lab/actions/workflows/ci.yml)

**[What’s new in 0.5.0](https://github.com/Huang-Yuchi/ranklens-lab/releases/tag/v0.5.0)** · [Download the offline demo](https://github.com/Huang-Yuchi/ranklens-lab/releases/download/v0.5.0/RankLens-Lab-0.5.0-offline.zip) and open `RankLens-Lab/START.html`. The Python 3.10+ core has no runtime dependencies and needs no API key.

## What changes when every method spends the same budget?

On ArguAna, three policies each scored **4,210 pairs**. A score-gap rule
reached 0.42690 nDCG@10. Ridge reached 0.42654 with the same skip-or-ten
choices and 0.43614 when allowed to choose two or five as well. The same
change in depth options hurt SCIDOCS slightly. No comparison passed the
Holm-adjusted 0.05 threshold across the 50 exploratory tests.

[![Inspect the five datasets, paired intervals and depths assigned within a batch](https://raw.githubusercontent.com/Huang-Yuchi/ranklens-lab/main/docs/comparison.png)](https://huang-yuchi.github.io/ranklens-lab/comparison.html?lang=en&dataset=arguana&control=ridge_flex-ridge_ten)

- **[Explore individual decisions](https://huang-yuchi.github.io/ranklens-lab/comparison.html?lang=en&dataset=arguana&control=ridge_flex-ridge_ten)** across 3,677 test queries in 124 batches. [Download the anonymized ledger](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/controlled.csv) or [reproduce the experiments](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/controlled.md).
- **[Train an MLP router](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/mlp.md)** with `python -m pip install "ranklens-lab[router]"` and `fit-router --predictor mlp`. Saved models plan with standard Python. Ridge stays the default. The five-seed MLP average trailed ridge slightly on each dataset.
- **[Compare research baselines](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/cutoff.md)** with Greedy-k and a Choppy Transformer adapted to a shared cap. Both constrained and unrestricted results are available.
- **[Read the LabPilot case study](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/labpilot.md)** on 63 local Qwen3 answers. Routing scored 10 pairs across 21 questions, versus 210 for full linear reranking. Dense retrieval alone matched the router’s 17 first-place hits. The app and private traces are outside this package.

## Planning cost and ranking quality

| Question | Measured outcome | Evidence |
| --- | --- | --- |
| How should we spend 900 scores across 300 queries? | On SciFact the router reached **0.6834 nDCG@10** vs **0.6642** for fixed top three. Both gained 22 first-place hits over BM25. Routing lost 8 while fixed depth lost 20. | [Six policies](https://huang-yuchi.github.io/ranklens-lab/lab.html?lang=en) |
| How close can a fast planner get to exact DP? | It matched **all 1,271 depth decisions** on three test collections. FiQA median planning time fell from **233.84 to 6.96 ms**, excluding model inference. | [Bound and five repeats](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/scaling.md) |
| Does a fixed pair count control token use? | Two 848-pair plans differed by 3,041 input tokens on NFCorpus. Under a 204,818-token cap, the token planner spent **204,807**. | [Token counts](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/tokens.md) |

[![Benchmark explorer for planning cost, token budgets, concurrent requests and cross-domain evaluation](https://raw.githubusercontent.com/Huang-Yuchi/ranklens-lab/main/docs/results.png)](https://huang-yuchi.github.io/ranklens-lab/results.html?lang=en)

## Pick a workflow

- **Review a change.** Drop a `report.json` from `compare` into the [report viewer](https://huang-yuchi.github.io/ranklens-lab/viewer.html?lang=en). Change the cutoff, trace rank changes and export the affected query IDs. Files stay on your device.
- **Serve concurrent requests.** Share one budget with [AsyncRouter](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/streaming.md). Bound outstanding work, enforce waiting deadlines and opt into the original ranking if the scorer fails.
- **Plan a large batch.** [Calibrate on past judgments](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/routing.md) and run `route --solver bounded`. A synthetic queue of 100,000 took 1.51 seconds to plan, excluding retrieval and scoring.
- **Test transfer.** Freeze one model trained on three calibration splits. [Evaluate 2,406 new queries](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/transfer.md) on ArguAna and SCIDOCS, with batch-level intervals and 30 shuffles.

**Does the router beat a simple rule?** Against prioritizing small first-stage
score gaps, transfer improved ArguAna by 0.0092 nDCG@10 (adjusted interval
[0.0013, 0.0183]). The gap rule led slightly on SCIDOCS and the interval
included zero. Routing finished ahead in 30/30 and 1/30 reshuffles respectively
on the same queries. Replay on your domain first. Across five datasets,
3,677 test queries produced [24,468 independently checked nDCG values](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/crosscheck.json).

## Does routing help after in-domain calibration?

We froze MS MARCO MiniLM-L6 and trained a small router per collection on
separate calibration queries. These are **1,271 official BEIR test queries**.
The main comparison caps spending at three pairs per query on average.

| nDCG@10 | BM25 | Fixed top 3 | Learned | Full reranking | Learned − fixed, paired 95% CI |
| --- | ---: | ---: | ---: | ---: | --- |
| [SciFact](https://huang-yuchi.github.io/ranklens-lab/lab.html?dataset=scifact&budget=3) | 0.6617 | 0.6642 | **0.6834** | 0.6705 | +0.0193 [+0.0044, +0.0355] |
| [NFCorpus](https://huang-yuchi.github.io/ranklens-lab/lab.html?dataset=nfcorpus&budget=3) | 0.3081 | 0.3137 | 0.3168 | **0.3234** | +0.0031 [−0.0023, +0.0084] |
| [FiQA](https://huang-yuchi.github.io/ranklens-lab/lab.html?dataset=fiqa&budget=3) | 0.2360 | 0.2471 | 0.2503 | **0.2728** | +0.0032 [−0.0032, +0.0102] |

The router used **3,813 of 12,086 pairs** across the three test queues.
Full reranking leads on FiQA and NFCorpus. Only SciFact's interval vs fixed
depth excludes zero. Comparisons with a simpler score-gap policy remain
inconclusive on all three. [See all controls, actual timings and caveats](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/study.md)
or [inspect the paired CSV](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/paired.csv).

## Use it on your search or RAG pipeline

- **[Plan before scoring](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/routing.md).** Fit ridge models to the measured gain of reranking 2, 5 or 10 passages. A multiple-choice knapsack solver maximizes predicted gain under a hard pair cap. Use `--plan-only` without test labels, then score only the selected pairs.
- **[Catch hidden regressions](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/audit.md).** Check overlapping groups such as language and product area in CI. Use paired intervals for nDCG and Holm-adjusted exact McNemar tests for first-place losses.
- **[Review the evidence](https://huang-yuchi.github.io/ranklens-lab/?lang=en).** Compare two runs, inspect changed passages, grade them blind and mine reviewed training pairs. The offline demo uses nine handcrafted examples.
- **[Bring existing results](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/integrations.md).** Import LangChain or LlamaIndex objects and saved Dify or RAGFlow responses. The core install has zero runtime dependencies and needs no API key.

## Quick install

Use Python 3.10 or newer in a virtual environment. The package and command
are called `ranklens-lab`. In Python, use `import ranklens_lab`. The similarly
named PyPI project `ranklens` is unrelated.

### Install from [PyPI](https://pypi.org/project/ranklens-lab/)

```sh
python -m pip install --upgrade ranklens-lab
ranklens-lab --version
ranklens-lab demo --out runs/demo
ranklens-lab viewer --output runs/viewer.html
```

Open `runs/viewer.html`, drop in `runs/demo/report.json`, select **Lost hits** and change the cutoff from 1 to 2. One of the two losses recovers a hit. The viewer command creates a new file. Reuse an existing viewer by opening it directly.

![Trace an individual rank change in the local viewer](https://raw.githubusercontent.com/Huang-Yuchi/ranklens-lab/main/docs/viewer.png)

Have separate calibration and test runs? Follow the [data layout](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/study.md#reproduce)
and run `python examples/pilot.py --dataset runs/study/scifact --out runs/pilot`.
The pilot matches the actual pair spend of fixed top three, then exports the
budget and a report. The output contains original queries. Keep it private.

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

[Why can a reranker hurt retrieval?](https://huang-yuchi.github.io/ranklens-lab/reranking.html)
In an earlier [SciFact BERT experiment](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/benchmark.md),
reranking ten results fixed **33** first-place misses but lost **30** existing
hits. This exploratory result motivated the separate calibration procedure above.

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
| Fit a router and score under a hard budget | `fit-router`, `route` | [Routing example](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/examples/route.py) |
| Block regressions by language or topic | `audit` | [CI walkthrough](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/audit.md) |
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

[Contributing](https://github.com/Huang-Yuchi/ranklens-lab/blob/main/CONTRIBUTING.md) · [GitHub releases](https://github.com/Huang-Yuchi/ranklens-lab/releases)
