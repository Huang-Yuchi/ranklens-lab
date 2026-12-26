# Capture LangChain and LlamaIndex results

RankLens Lab accepts live framework objects and plain dictionaries through
the same Python API. It never calls a hosted model, fetches documents, or
includes arbitrary metadata in the exported corpus. The incoming list order
defines rank. You supply stable document IDs that match your judgments.

## Run a small comparison

From a checkout with RankLens Lab installed, run

```sh
python -m pip install "langchain-core>=1,<2" "llama-index-core>=0.14,<0.15"
python examples/frameworks.py
```

Open `runs/frameworks/index.html`. The example constructs two documents in
memory using the actual framework classes. Their rankings are synthetic.
It needs no API key, model download or vector database. The corpora are
identical, so a changed hit comes entirely from reordering. See the
[example source](../examples/frameworks.py) for the complete comparison.

## Capture a query from your application

For a LangChain retriever returning
[Document](https://reference.langchain.com/python/langchain-core/documents/base/Document)
objects, call the adapter immediately after retrieval.

```python
from ranklens_lab.frameworks import from_langchain

hits = retriever.invoke(question)
run, passages = from_langchain("q1", hits, id_key="chunk_id")
```

If your vector store returns `(Document, score)` pairs, pass the list of pairs
directly. Check whether a larger number indicates a better match. For example,
if your store returns increasing distances, use

```python
hits = vector_store.similarity_search_with_score(question, k=10)
run, passages = from_langchain("q1", hits, id_key="chunk_id", score_mode="distance")
```

With LlamaIndex, pass a list of text
[NodeWithScore](https://developers.llamaindex.ai/python/framework-api-reference/schema/#nodewithscore)
objects, for example from `index.as_retriever()`.

```python
from ranklens_lab.frameworks import from_llamaindex

hits = index.as_retriever(similarity_top_k=10).retrieve(question)
run, passages = from_llamaindex("q1", hits, id_key="chunk_id")
```

Each call returns one run row and a dictionary mapping document IDs to
passage text. To write them to disk for one query, use

```python
from ranklens_lab import write_jsonl

write_jsonl("run.jsonl", [run])
write_jsonl("corpus.jsonl", ({"id": key, "text": value} for key, value in passages.items()))
```

For multiple queries, collect one row per query, including empty results.
Reject conflicting text for the same ID when combining passages. Prefer the
original full corpus for comparisons, as retrieved passages alone can omit
judged documents. See [data contracts](format.md).

## Use saved data without installing the frameworks

Save one JSON object per line. For example, put this record in `langchain.jsonl`.

```jsonl
{"id":"q1","payload":[{"id":"a","page_content":"CUDA 11.8 guide"},{"id":"b","page_content":"CUDA 12.1 guide"}]}
```

For LlamaIndex, put the following record in `llamaindex.jsonl`.

```jsonl
{"id":"q1","payload":[{"node":{"id_":"b","text":"CUDA 12.1 guide"},"score":0.9},{"node":{"id_":"a","text":"CUDA 11.8 guide"},"score":0.5}]}
```

Use this judgment in `queries.jsonl` for the small example above.

```jsonl
{"id":"q1","query":"Which guide covers CUDA 12.1?","qrels":{"a":0,"b":3}}
```

```sh
ranklens-lab import-run --source langchain --input langchain.jsonl --out runs/lc
ranklens-lab import-run --source llamaindex --input llamaindex.jsonl --out runs/li
ranklens-lab compare --queries queries.jsonl --baseline runs/lc/run.jsonl --candidate runs/li/run.jsonl --corpus runs/lc/corpus.jsonl -k 1 --out runs/comparison
```

The adapter accepts LangChain `model_dump()` documents, constructor data in
`to_json()` and scored pairs as `[document, score]` or
`{"document": document, "score": 0.7}`. Export LlamaIndex text results
using `model_dump(mode="json")`. Only include needed fields in saved data.
Model dumps can contain embeddings or private metadata.

## Resolve IDs and interpret scores

- With `id_key="chunk_id"`, every result must carry that metadata key.
  For custom mappings the SDK also accepts a callable receiving the document
  or the unwrapped node. For example, use
  `id_key=lambda node: node.metadata["slug"]` with live objects.
- Without an override, LangChain uses `id`, and LlamaIndex uses `node_id`
  then `id_`. Both fall back to metadata `id` and then `doc_id`. Require
  a nonempty string without surrounding whitespace. An automatically generated
  ID can change after reindexing. Prefer a stable chunk key in that case.
- Duplicate IDs raise an error. With `deduplicate=True` the adapter keeps
  the first occurrence if the text matches exactly. Conflicting text always
  fails. Do not reuse a source ID across distinct chunks.
- `score_mode="auto"` retains scores only if every hit has a finite numeric
  score and they are nonincreasing. Missing or unsorted scores produce an
  order-only run. Malformed numeric values raise an error.
  `"similarity"` requires descending scores, including ties.
  `"distance"` requires ascending distances and negates them.
  `"discard"` ignores the score field. RankLens never sorts on import.

## Return objects to an existing chain

```python
from pathlib import Path
from ranklens_lab.frameworks import rerank_results
from ranklens_lab.learning import load_scorer

score = load_scorer(Path("model.json"))
ranked = rerank_results(question, hits, score, framework="llamaindex", depth=5)
```

Use `framework="langchain"` for LangChain results. This returns a new list of
the original objects in model order. All original metadata and retrieval
scores remain attached. Downstream components should respect this order.
Sorting again by the original scores would undo the reranking.
