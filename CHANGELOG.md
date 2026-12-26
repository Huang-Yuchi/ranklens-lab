# Changelog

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
