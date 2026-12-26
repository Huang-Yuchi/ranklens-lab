# Retrieve, fuse and rerank

Use `search` to build a baseline, `fuse` to combine independent ranked lists,
and `rerank` to change the order of an existing candidate pool. Each function
returns ordinary records you can save as JSONL. None needs relevance labels.

## Start with text

```python
from ranklens_lab import write_jsonl
from ranklens_lab.retrieval import fuse, rerank, search

corpus = {
    "a": "A large learning rate can make training unstable.",
    "b": "A small learning rate can slow convergence.",
    "c": "训练震荡可能与学习率过大有关。",
}
queries = {"en": "learning rate", "zh": "学习率"}

bm25 = search(corpus, queries)
tfidf = search(corpus, queries, method="tfidf")
fused = fuse([bm25, tfidf], depth=10)
write_jsonl("fused.jsonl", fused)
print(fused[1]["ranking"])  # ['c']
```

IDs are trimmed nonempty strings. Tied retrieval scores sort by document ID,
ascending. A query without any lexical match gets an empty ranking. Keep
that query in the run so that evaluation reflects missed results.

| `method` | Ranking rule | Additional inputs |
| --- | --- | --- |
| `bm25` | BM25 with k1 = 1.2 and b = 0.75 | None |
| `tfidf` | Cosine on log TF and smoothed IDF | None |
| `rrf` | Reciprocal rank fusion of BM25 and TF-IDF | None |
| `dense` | Exact cosine over embeddings | Model or vectors |
| `hybrid` | Reciprocal rank fusion of BM25 and dense | Model or vectors |

All lexical paths use Unicode NFKC normalization, case folding, word tokens
and overlapping Han characters and pairs. For example, `学习率` yields
`学`, `习`, `率`, `学习` and `习率`. The tokenizer does not translate between
languages. BM25 counts each distinct query term once and uses
`ln((N + 1) / (df + 0.5))`. TF-IDF uses `1 + ln(tf)` multiplied by
`1 + ln((N + 1) / (df + 1))` on both sides. It ignores unknown query terms.

RRF adds `1 / (rrf_k + rank)` for each list that contains the document.
Ranks start at one. The default `rrf_k` is 60. In `search`, both fusion
methods pool up to `max(100, depth)` results per source. The standalone
`fuse` uses every provided rank. Pass the same query IDs in each run, even
if a retriever returned no documents. Run order determines query output
order, starting with the first run.

## Try exact dense search without a model download

These two-dimensional vectors are synthetic. For an experiment, prepare
both sides using the same encoder and its prescribed query/document format.

```python
dense = search(
    corpus,
    queries,
    method="dense",
    doc_vectors={"a": [1, 0], "b": [0, 1], "c": [1, 1]},
    query_vectors={"en": [0, 1], "zh": [1, 1]},
    depth=3,
)
assert dense[0]["ranking"] == ["b", "c", "a"]
assert dense[1]["ranking"] == ["c", "a", "b"]
```

The vector keys must match their respective ID sets exactly. All vectors
must have one common dimension, a positive norm and finite coordinates.
The dependency-free implementation performs an exhaustive scan. For a large
index, export ranked lists from your vector database and pass them directly
to the evaluation or reranking functions.

## Use a local Sentence Transformers model

Install the dense extra from the repository root with
`python -m pip install ".[dense]"`. Point `model` at a trusted local model
directory or a Hub ID. A Hub ID can trigger network downloads. The default
device is CPU and the encoder has remote code disabled.

```python
hybrid = search(
    corpus,
    queries,
    method="hybrid",
    model="./models/multilingual-encoder",
    device="cpu",
    batch_size=32,
    depth=20,
)
```

When available, the encoder's `encode_query` and `encode_document` methods
supply task-specific prompts. Older versions fall back to `encode`. Check
the model's prompt and truncation requirements. Documents are encoded
in batches once for the call. Each query is encoded individually. Exact
search stores the entire embedding matrix in memory.

## Spend a controlled reranking budget

A scorer accepts one list of `(query_text, document_text)` pairs per
eligible query and returns one finite score per pair. Higher is better.
For example, this tiny rule favors documents containing "small". Substitute
a [trained scorer](training.md) for a learned ranking.

```python
def prefer_small(pairs):
    return [float("small" in doc) for query, doc in pairs]


updated = rerank(corpus, queries, fused, prefer_small, depth=2)
assert updated[0]["ranking"][0] == "b"
assert updated[1]["scored_pairs"] == 0  # only one candidate
write_jsonl("reranked.jsonl", updated)
```

- `depth` limits the prefix to reorder. The remaining documents stay in
  place. Ties preserve the original order. Lists shorter than two and
  `depth=1` never call the scorer.
- With `margin=0.1`, the scorer skips queries whose original top score
  exceeds the second by at least 0.1. This requires aligned baseline
  scores. Choose a margin on held-out development data for each retrieval
  method. Gaps on RRF, cosine and BM25 scales have different meanings.
- `scored_pairs` counts actual pair evaluations for this invocation.
  A smaller count alone cannot establish lower end-to-end latency.
- A reranked prefix and untouched tail use different score scales, so
  partial reranking omits `scores`. Fully rescored lists carry new scores.
  Skipped lists keep any original scores. Use ranks to compare runs.

## Timing and fair comparisons

`search` records `latency_ms` per query, including query processing and
ranking. Corpus indexing, model startup and precomputed vector preparation
are outside this timer. Offline `fuse` omits latency because the source
retrievers may run concurrently. `rerank` records `rerank_ms` per query and
adds that duration to `latency_ms` when the input has one. The sum estimates
serial work. Measure actual service latency separately.

Evaluate multiple rerankers on the exact same saved candidates. Include
the number of documents scored and how often the margin gate skips a query.
Changing chunk size also changes the units being ranked. See
[evidence mapping](evidence.md) for comparisons across chunking policies.
