# Audit Dify and RAGFlow retrieval responses

Use these adapters when you can export the response from an existing search
service. They read saved JSON, issue no HTTP requests and require no API keys.
Run `python examples/platforms.py` from an installed checkout for an offline
[worked example](../examples/platforms.py). The example uses invented records
and shared passage IDs. It illustrates the format without benchmarking either
service.

## Export one query per line

Send the same evaluation queries through each pipeline. Keep each stable
query ID alongside its parsed response body. Do not copy HTTP headers, API
keys, account details or unrelated chat history into your exports.

For **Dify**, save the response from
[Retrieve Chunks](https://docs.dify.ai/en/api-reference/knowledge-bases/retrieve-chunks-from-a-knowledge-base-test-retrieval).
A minimal row for `dify.jsonl` is

```json
{"id":"q1","payload":{"records":[{"segment":{"id":"s1","content":"Reset your password."},"score":0.9}]}}
```

For **RAGFlow**, save a response from the
[Retrieve chunks API](https://ragflow.io/docs/v1.1.0/http_api_reference#retrieve-chunks).
A minimal row for `ragflow.jsonl` is

```json
{"id":"q1","payload":{"code":0,"data":{"chunks":[{"id":"s1","content":"Reset your password.","similarity":0.6}],"total":1}}}
```

Convert either or both files from your working directory.

```sh
ranklens-lab import-run --source dify --input dify.jsonl --out runs/dify
ranklens-lab import-run --source ragflow --input ragflow.jsonl --out runs/ragflow
```

Each output contains a `run.jsonl` and a `corpus.jsonl` of the retrieved
passages. See [the comparison workflow](integrations.md) for preparing judgments.
Use your complete reference corpus when evaluating a missed passage. A
retrieval export contains only what that run returned.

For one response body saved as raw JSON, skip the wrapper by supplying
the matching evaluation query ID on the command line.

```sh
ranklens-lab import-run --source dify --query-id q1 --input response.json --out runs/single
```

## Which fields are read?

| Source | Result list | Default passage ID | Passage text | Score |
| --- | --- | --- | --- | --- |
| Dify internal knowledge | `records` | `segment.id` | `segment.content` | `score` |
| Dify external knowledge | `records` | Flat record rules below | `content` | `score` |
| Dify knowledge node | `result` | Flat record rules | `content` | `metadata.score` |
| Dify workflow | `outputs.result` or `data.outputs.result` | Flat record rules | `content` | `metadata.score` |
| Dify chat resources | `metadata.retriever_resources` | `segment_id` for standard records | `content` | `score` |
| RAGFlow retrieval | `data.chunks` | `id`, then `chunk_id` | `content` | `similarity` |

For flat Dify records, the first non-null ID in `metadata.segment_id`,
`segment_id`, `metadata.chunk_id`, `chunk_id`, `id` wins. A top-level `score`
takes precedence over `metadata.score`. For a workflow, expose the
[Knowledge Retrieval result](https://docs.dify.ai/en/self-host/use-dify/nodes/knowledge-retrieval)
as an array named `result` on the
[Output node](https://docs.dify.ai/en/self-host/use-dify/nodes/output).
Provide a completed response object, without streaming event framing.

Dify's [external knowledge API](https://docs.dify.ai/en/cloud/use-dify/knowledge/external-knowledge-api)
allows arbitrary metadata. If you already store a stable passage ID in
`metadata.passage_id`, pass `--id-key metadata.passage_id`. The path is
relative to each individual hit. For an internal Dify segment, keep the
`segment.` prefix. A title or parent document ID is generally shared across
multiple chunks. The adapters never silently substitute either one.

## Python API and pagination

```python
from ranklens_lab.platforms import from_dify, from_ragflow

record = {"content": "保留权重", "metadata": {"passage_id": "keep"}}
run, corpus = from_dify("q1", {"records": [record]}, id_key="metadata.passage_id")
assert run == {"id": "q1", "ranking": ["keep"]}

first = {"code": 0, "data": {"chunks": [{"id": "a", "content": "One"}]}}
second = {"code": 0, "data": {"chunks": [{"id": "b", "content": "Two"}]}}
run, corpus = from_ragflow("q2", [first, second])
assert run["ranking"] == ["a", "b"]
```

For RAGFlow, supply one page or a list of complete response envelopes from
the same query in page order. A list can also be used as the JSONL `payload`.
No additional pages are fetched. `total` can exceed the number of returned
chunks. Keep the same retrieval depth on both sides and do not include
aggregations in the ranking. Incomplete pages and API failures can easily
look like retrieval misses. Check HTTP status before recording a response.

## Before interpreting results

- Align passage identity across runs. Two installations can assign different
  IDs to the same text. Use a shared canonical key or map evidence back to
  [source spans](evidence.md). Confirm that every shared ID retains its text.
- Order is authoritative. Scores are included only when all hits have finite
  numbers in nonincreasing order. Missing, null or out-of-order scores leave
  a ranking without scores. An invalid score type raises an error. Avoid
  comparing absolute score scales across engines.
- A successful empty list is a valid miss. Duplicate IDs, missing content,
  non-string IDs, a failed Dify workflow or a RAGFlow response without integer
  `code: 0` raise `ValueError`. Response text and raw error messages are
  excluded from the conversion error.
- Only selected passage text, IDs and eligible scores enter the converted
  data. The text itself can still be sensitive. Keep exported files and
  generated HTML private. The tests use synthetic fixtures based on the linked
  contracts. Validate your own service version on a redacted sample first.
