# Changelog

## [0.5.0](https://github.com/Huang-Yuchi/ranklens-lab/releases/tag/v0.5.0)

- Train a multidepth neural predictor with `fit-router --predictor mlp`. Saved
  JSON models run without PyTorch. Ridge remains the default.
- [Inspect 50 paired comparisons](https://huang-yuchi.github.io/ranklens-lab/comparison.html) online or offline, including
  controls for actual scoring cost and the distribution of prefix lengths.
- [Compare cutoff policies](docs/cutoff.md) against Greedy-k and a Transformer
  adapting Choppy to the same batch cap.
- [Read the LabPilot trial](docs/labpilot.md) with real local retrieval,
  evidence citations, generation and agent decisions. The separate app,
  model files, private questions and generated answers stay outside this package.

## [0.4.0](https://github.com/Huang-Yuchi/ranklens-lab/releases/tag/v0.4.0)

- Allocate large queues with `route --solver bounded`. Each plan comes with a
  bound on lost **predicted** gain. Pass aligned `--token-lengths` to cap
  unpadded input tokens instead of pair counts.
- Share a budget across concurrent calls to `AsyncRouter`. Bound the backlog,
  account for cancelled work and choose how to handle scoring failures.
- Run `ranklens-lab viewer` to export an offline browser tool for existing
  reports. Change the cutoff, trace lost hits and export the affected IDs.
- [Explore the benchmarks](https://huang-yuchi.github.io/ranklens-lab/results.html) including a frozen-router study
  on two held-out domains and a cross-check against TREC evaluation.

## 0.3.0

- Learn per-query nDCG gains on calibration data. Allocate a hard pair budget
  with `fit-router` and `route`. Inspect a plan before loading the reranker,
  replay saved scores or execute selected prefixes in length-bucketed batches.
- Audit overlapping query groups with `audit`, paired nDCG intervals, exact
  one-sided McNemar tests and Holm-adjusted regression checks.
- [Explore three BEIR collections](https://huang-yuchi.github.io/ranklens-lab/lab.html)
  across 11 budget settings. Recompute headline metrics from a text-free CSV.
- The base install still uses only the Python standard library.

## 0.2.0

- Import LangChain documents, LlamaIndex nodes, Dify responses and RAGFlow pages
  with the same `import-run` command or use the Python adapters.
- Rerank original framework objects without dropping metadata. Preserve returned
  order and distinguish distances from similarities.
- Combine multiple `--corpus` files for comparison. Refuse conflicting passage
  text under the same ID.
- [Read the study](https://huang-yuchi.github.io/ranklens-lab/reranking.html)
  and reproduce its gain/loss breakdown from the saved BM25 scores.

## 0.1.0

- Paired top-k metrics, bootstrap intervals and command-line regression gates.
- English and Chinese offline comparison, blind review and JSONL adjudication.
- BM25, TF-IDF, dense cosine, reciprocal rank fusion and evidence span remapping.
- Judgment-aware hard-negative mining, a CPU pairwise ranker and optional
  Transformer training with teacher distillation.
- Selective reranking and score replay to measure the quality / cost trade-off.
- Local TREC and project importers, a SciFact reproduction and browser smoke tests.
