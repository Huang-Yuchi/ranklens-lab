# Set a token budget for reranking

[中文快速上手](#中文快速上手) · [CLI](#use-your-own-lengths) · [Measurements](#what-changed-on-beir) · [Reproduce](#reproduce)

A short question paired with a sentence can cost much less than the same
question paired with an entire abstract. On NFCorpus, two plans that each
scored **848 pairs** consumed **204,818** and **207,859** input tokens.
RankLens can cap the total number of unpadded tokens going into your
reranker, using measured pair lengths in retrieval order.

## Use your own lengths

Keep [the router and first-stage run](routing.md#train-plan-and-run) unchanged.
Supply an additional local UTF-8 JSONL file, with one row per query.

```json
{"id":"q1","ranking":["A","B","C"],"lengths":[20,30,40]}
{"id":"q2","ranking":["B","D"],"lengths":[60,50]}
```

- Use the same query IDs and ordered document IDs as the baseline, including
  empty and singleton pools. An empty ranking takes an empty list.
- Each positive integer counts **one complete query–document pair** after
  truncation, including repeated question tokens and special tokens.
  Measure with your reranker's tokenizer and settings before adding padding.
- Regenerate the file if any text, tokenizer or truncation settings change.
  RankLens can verify IDs, order and count. Reusing an ID for changed text
  can invalidate the supplied costs without triggering an error.

```sh
ranklens-lab route --router router.json --queries test/queries.jsonl --baseline test/bm25.jsonl --token-lengths lengths.jsonl --budget 100000 --solver bounded --plan-only --output plan.jsonl
```

With `--token-lengths`, the first line of standard output reports
`budget_unit` as `tokens`. Both `spent` and `budget` use this unit. The output
JSONL still gives the chosen **document depth** per query. Replace
`--plan-only` with `--scored test/full.jsonl` for replay or
`--model ./checkpoint --corpus corpus.jsonl` for inference. Omit
`--token-lengths` to return to a pair budget.

### Generate lengths for a custom run

From the repository root, the [measurement helper](../scripts/token_budget.py)
can prepare a file for any local cross-encoder using the same paired input
format and a 256-token limit. Install the neural extra and use your own
checkpoint. For other truncation rules, adapt the tokenizer call to match
your scorer first.

```python
from pathlib import Path
from transformers import AutoTokenizer
from ranklens_lab import load_corpus, read_jsonl
from ranklens_lab.data import texts
from scripts.token_budget import lengths_file, measure_lengths

tok = AutoTokenizer.from_pretrained("./checkpoint", local_files_only=True)
queries = texts(read_jsonl("test/queries.jsonl"), "query")
corpus = load_corpus("corpus.jsonl")
run = read_jsonl("test/bm25.jsonl")
costs = measure_lengths(tok, queries, corpus, run)
lengths_file(Path("lengths.jsonl"), run, costs)
```

### Python example

```python
from ranklens_lab.costs import plan_tokens

forecasts = {
    "q1": {0: 0.0, 2: 0.4, 3: 0.7},
    "q2": {0: 0.0, 2: 0.8},
}
lengths = {"q1": [20, 30, 40], "q2": [60, 50]}
result = plan_tokens(forecasts, lengths, budget=90)
assert result.plan == {"q1": 3, "q2": 0}
assert result.spent == 90
```

For q1 the two nonzero actions cost 50 and 90 tokens. The only nonzero
action for q2 would cost 110. The solver keeps each prefix intact.
For real data, use `routing.predict` to obtain the forecasts. The Python API
accepts extra tail costs beyond the modeled depths and also works with
other positive integer costs that add across documents.

Internally, the cost of depth $d$ is the sum of the first $d$ lengths.
Positive increments make the mapping reversible. The [bounded planner](scaling.md)
solves on costs and maps the choices back to depths. Its `gap` covers
the loss in **predicted** gain against the best plan under the supplied
costs. Its `price` is now expressed in gain per token.

## What changed on BEIR?

We used the [same fixed candidate pools, gain predictions and cached MiniLM
scores](study.md) as the original experiment. Each collection gets its own
token cap, equal to what fixed top three actually consumed. The original
pair policy is a reference that can exceed this cap. Its pair allowance
is three times the number of queries. The token policy sees pair lengths
and forecasts before any test judgments or reranker scores are applied.

| Dataset | Policy | Pairs | Tokens | Over token cap | nDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| SciFact | Fixed top three | 900 | 224,285 | 0 | 0.6642 |
| | Pair budget | 900 | 223,348 | 0 | 0.6834 |
| | Token budget | 900 | 223,348 | 0 | 0.6834 |
| NFCorpus | Fixed top three | 848 | 204,818 | 0 | 0.3137 |
| | Pair budget | 969 | 236,983 | 32,165 | 0.3168 |
| | Pair budget matched to actual fixed count | 848 | 207,859 | 3,041 | 0.3157 |
| | Token budget | 843 | 204,807 | 0 | 0.3157 |
| FiQA | Fixed top three | 1,944 | 366,014 | 0 | 0.2471 |
| | Pair budget | 1,944 | 365,236 | 0 | 0.2503 |
| | Token budget | 2,046 | 365,958 | 0 | 0.2511 |

**Why two NFCorpus controls?** Short pools make fixed top three use only
848 of 969 available scores. The original pair policy can shift the spare
scores to other queries. To isolate the effect of differing lengths, we
reran the pair solver at a cap of 848. Even at that count, it overspent
by 3,041 tokens. The token plan stayed 11 tokens below the cap. Its
nDCG@10 was 0.315680 versus 0.315701 for that matched reference.

**The result depends on the collection.** FiQA scored 102 more pairs than
fixed top three within the same allowance. SciFact made exactly the same
depth choices as the pair policy. These are descriptive replays on the
existing test queries. Small nDCG changes here do not establish superiority.
[Download the aggregate results](tokens.json) for exact values and bounds.

### What the cap covers

We tokenized all 12,096 first-stage candidate pairs on CPU using
`BertTokenizerFast` from the pinned MiniLM checkpoint, with pair truncation
at 256 tokens and special tokens included. This includes ten singleton
pools where no scores are needed. The charge applies only to the selected
inputs. Tokenizing the entire candidate pool has its own cost.

The measured cap excludes batch padding, calibration and retrieval. GPU
memory, actual execution time and billing may depend on batch shape and
other factors. Measure those separately for the serving stack you use.

## Reproduce

Start at the repository root after running the [study preparation](study.md#reproduce)
for all three collections. Keep the local tokenizer files in `data/minilm`.
The script verifies their digests and uses cached model scores without
loading the model or requiring a GPU.

```sh
python scripts/token_budget.py --runs runs/study --model data/minilm --lengths-out runs/lengths --output runs/tokens.json
```

The optional `--lengths-out` directory holds aligned JSONL files with
query and document IDs. Keep these files local. After running
`scripts/study.py` to create the routers, try the NFCorpus plan.

```sh
ranklens-lab route --router runs/study/nfcorpus/router.json --queries runs/study/nfcorpus/test/queries.jsonl --baseline runs/study/nfcorpus/test/bm25.jsonl --token-lengths runs/lengths/nfcorpus.jsonl --budget 204818 --solver bounded --plan-only --output runs/token-plan.jsonl
```

## 中文快速上手

按文档对数限制重排工作量时，长文档可能让同样的打分次数消耗更多 token。
NFCorpus 上，同样打分 848 次，固定前三消耗 204,818 个 token，按文档对数分配
消耗 207,859 个 token。改用 token 预算后，系统选择了 843 对，实际消耗
204,807 个 token，nDCG@10 为 0.3157。

给 `route` 加上 `--solver bounded --token-lengths lengths.jsonl`，
`--budget` 就按 token 计量。每条记录保存问题 ID、按原顺序排列的文档 ID
和对应的模型输入长度。长度要包含问题、文档和特殊 token，按实际模型设置
截断，排除批次补齐。返回结果仍是每道题重排多少篇。预先分词也有成本，
显存和延迟需要另行测量。
