# Bring your retriever to RankLens Lab

[中文快速上手](#中文快速上手) · [Python objects](frameworks.md) · [Platform payloads](platforms.md) · [TREC files](trec.md)

Capture the **ranked passages** immediately after retrieval. Keep one stable query ID across both systems. The adapters accept live Python results or local response files. They do not send data, run a framework server or call a paid API.

| Source | One query's payload | Default passage identity |
| --- | --- | --- |
| `langchain` | Documents or pairs of document and score | Document ID, then metadata ID |
| `llamaindex` | Text nodes with scores | Node ID, then metadata ID |
| `dify` | Knowledge retrieval, workflow or chat response | Segment or chunk ID |
| `ragflow` | Retrieval response or ordered pages | Chunk ID |

## One-minute comparison

Take a query about preserving local model files. One pipeline found only a page about removing downloads. Another found instructions for clearing temporary files. Save each example below in a separate UTF-8 file.

**queries.jsonl** contains the question and independent human judgments.

```jsonl
{"id":"q1","query":"Clear cache without losing weights","qrels":{"keep":3,"delete":0}}
```

**old.json** is a Dify response.

```json
{"records":[{"segment":{"id":"delete","content":"Remove all downloaded weights."},"score":0.94}]}
```

**new.json** is a RAGFlow response. These synthetic examples share a canonical passage ID scheme.

```json
{"code":0,"data":{"chunks":[{"id":"keep","content":"Clear only temporary files and retain weights.","similarity":0.85}]}}
```

Run the following from that directory.

```sh
ranklens-lab import-run --source dify --input old.json --query-id q1 --out old
ranklens-lab import-run --source ragflow --input new.json --query-id q1 --out new
ranklens-lab compare --queries queries.jsonl --baseline old/run.jsonl --candidate new/run.jsonl --corpus old/corpus.jsonl --corpus new/corpus.jsonl -k 1 --out report
```

Open `report/index.html`. There should be one new hit. Here the candidate pool changed, so the result cannot isolate the effect of a reranker.

## Many queries

Omit `--query-id` to read one capture per line. Use a new output folder for each run. The following `results.jsonl` contains one scored LangChain pair and one empty retrieval.

```jsonl
{"id":"q1","latency_ms":14.2,"payload":[[{"page_content":"Keep downloaded weights.","metadata":{"chunk_id":"k1"}},0.91]]}
{"id":"q2","latency_ms":8.5,"payload":[]}
```

```sh
ranklens-lab import-run --source langchain --input results.jsonl --id-key chunk_id --out captures
```

Each row's `payload` contains the response for one query. The same wrapper works for the other three sources. For LlamaIndex one serialized row could be

```jsonl
{"id":"q1","payload":[{"node":{"id_":"k1","text":"Keep downloaded weights."},"score":0.86}]}
```

- The output directory holds `run.jsonl` and `corpus.jsonl`. Empty rankings stay in the run. Only retrieved documents enter this partial corpus. Supply the full corpus too if it contains judged positives missing from both runs, or omit all corpus arguments for ID-only evaluation.
- Preserve the same passage IDs for the same text across runs. Pin a shared index or supply `--id-key`. Normalizing IDs does not establish shared semantics. Conflicting texts under the same ID are rejected. For changed chunk boundaries, [label source spans](evidence.md).
- Scores are never used to reorder inputs during import. Use `--score-mode distance` for lower-is-better framework distances. Use `--deduplicate` only for exact repeated framework results. See [framework rules](frameworks.md).
- Judgments are separate. An unreviewed query is not a verified unanswerable one. Never infer relevance from similarity. Check the [evaluation contract](format.md).
- No request headers, tool logs or extra metadata are copied by the adapters. IDs and passage text may still be sensitive. Redact before sharing.

## Python workflow

```python
from ranklens_lab import read_jsonl, write_jsonl
from ranklens_lab.integrations import collect

run, passages = collect("langchain", read_jsonl("results.jsonl"), id_key="chunk_id")
write_jsonl("run.jsonl", run)
write_jsonl("corpus.jsonl", ({"id": k, "text": v} for k, v in passages.items()))
```

Individual adapters and the `rerank_results` helper are described in [frameworks](frameworks.md) and [platforms](platforms.md). You can use the exported files with any [review](review.md) or [training](training.md) workflow.

## 中文快速上手

1. 保留原始排序结果。一次查询保存为 JSON，多个查询按上面的 JSONL 示例记录，每行包含同一个问题的稳定 ID 和返回结果 `payload`。不需要上传 API 密钥或部署新服务。
2. 根据检索来源选择 `langchain`、`llamaindex`、`dify` 或 `ragflow`。先照本文的三个文件和三行命令跑一遍，输出目录要选新的空目录。
3. 两套系统必须使用一致的证据 ID。如果每次查询重新生成随机 ID，先映射到相同的知识库切片编号。可重复使用 `--corpus` 合并证据。相同 ID 对应的正文不一致时会报错。
4. 单独提供人工标注，不要用模型分数代替标签。打开本地的报告，检查丢失命中的查询，在盲审中给候选评分。若同时换了检索器和重排器，应分别固定其中一个重跑，避免归因错误。

[在线体验盲审](https://huang-yuchi.github.io/ranklens-lab/?lang=zh#review) · [阅读重排实验](https://huang-yuchi.github.io/ranklens-lab/reranking.html)
