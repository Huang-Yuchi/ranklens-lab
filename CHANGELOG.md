# Changelog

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
