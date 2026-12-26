# Would you ship a better average if payment search got worse?

[中文快速上手](#中文快速上手) · [Example code](../examples/audit.py) · [Input format](format.md)

One hundred synthetic queries illustrate a release decision. The candidate gains
31 first-place hits and loses 16. In the payment group, it gains **one** and
loses **twelve**. The `audit` command can block this change even as overall
nDCG improves.

| Group | Queries | nDCG@10 before → after | Hit@1 gained / lost | Adjusted p | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Overall | 100 | 0.8856 → 0.9409 | 31 / 16 | 1.0000 | Pass |
| Catalog | 70 | 0.8418 → 0.9789 | 30 / 4 | 1.0000 | Pass |
| Payments | 30 | 0.9877 → 0.8524 | 1 / 12 | 0.0085 | Block |

These changes are planted to test the check. The full report also includes two
language groups. Each question belongs to one language and one topic.

## Reproduce the block

From an installed checkout, run the example to create three files. The second
command intentionally exits **1** after writing the report.

```sh
python examples/audit.py
ranklens-lab audit --queries runs/audit-example/queries.jsonl --baseline runs/audit-example/old.jsonl --candidate runs/audit-example/new.jsonl --require payments --block-top1-regression --out runs/audit
```

For your own runs, add `slices` to each judged query. Keep the same query ID
across both ranked runs. No passage text or model access is required.

```jsonl
{"id":"q1","query":"How can I check a refund?","qrels":{"status":2,"policy":0},"slices":["en","payments"]}
```

Names use letters, digits, underscores, dots or hyphens. Start with a letter,
digit or underscore and use at most 64 characters. Avoid duplicate labels.
`overall` is reserved. A missing field or empty list puts a query only in
`overall`. Label each intersection explicitly if you need to check it, e.g.
`en-payments`. Adding two labels checks them separately.

### Try it on real retrieval results

In the [SciFact experiment](benchmark.md) with training seed 42, the mean
nDCG@10 rose by 0.0051. The 146 queries where BM25's first two scores
differed by at least 5 went the other way. Their nDCG fell by 0.0427,
with **4 gained and 17 lost** first-place hits. For the other 154 queries
nDCG rose by 0.0505. This is a retrospective diagnostic. We chose the gap
threshold after inspecting this run, so any p-value from the replay is
exploratory. Freeze the rule before testing on fresh queries.

Run this after the benchmark has written `runs/s42`.

```python
from pathlib import Path
from ranklens_lab import read_jsonl
from ranklens_lab.audit import audit, summary

root = Path("runs/s42")
queries = read_jsonl(root / "queries.jsonl")
old = read_jsonl(root / "bm25.jsonl")
new = read_jsonl(root / "bert.jsonl")
scores = {r["id"]: r["scores"] for r in old}
for q in queries:
    first, second = scores[q["id"]][:2]
    q["slices"] = ["large-gap" if first - second >= 5 else "small-gap"]
print(summary(audit(queries, old, new, block_top1_regression=True)))
```

### Compare domains

After caching full reranker scores with [prepare_study.py](../scripts/prepare_study.py)
for NFCorpus, SciFact and FiQA, pass their common parent directory.

```sh
python examples/audit.py --study-root runs/study
```

This compares each dataset's `test/bm25.jsonl` against `test/full.jsonl`
using the paired labels in `test/queries.jsonl`. The example only prints
aggregates. Query IDs are namespaced by dataset. The overall row weights
each judged query equally, so larger datasets contribute more. Interpret
per-dataset changes in light of their different labeling protocols.
Use the `audit` CLI for a blocking exit code.

## Decide what should block a release

Start with coverage. Then select one or more quality checks before opening the
candidate results. All enabled checks apply to every eligible group, including
the full set. Repeat `--require` to protect additional groups.

| Option | Behavior |
| --- | --- |
| `--min-size 20` | Require 20 queries with positive judgments. Smaller optional groups show as skipped. |
| `--require payments` | Block if payments is missing or too small. The overall set is always required. |
| `--min-ndcg 0.70` | Block if candidate mean nDCG is below 0.70. |
| `--max-drop 0.02` | Block if the lower end of the paired 95% nDCG change interval is below −0.02. Wide uncertainty can block even a small gain. |
| `--block-top1-regression` | Block an adverse change in first-place hits with Holm-adjusted one-sided p ≤ 0.05. |

The default checks coverage only. `-k` sets the nDCG cutoff (default 10).
First-place gains and losses always use rank 1. Queries without a positive
judgment contribute to total counts only. Missing run rows are errors. Use an
empty ranking to record an unsuccessful retrieval.

### How the evidence is computed

**First-place hits.** For each eligible group, condition on the number of
queries that switched hit status. Under equal odds of gain and loss, count
how often at least the observed number of losses would occur. This is the
[exact McNemar calculation](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html)
with a [one-sided binomial tail](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/binom.test.html).
An unchanged group has p = 1. In the example, 12 or 13 losses among 13
switches has probability 14/8192. This is the smallest p among the five
eligible groups, so its [Holm correction](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)
gives 5 × 14/8192 ≈ 0.0085. The correction covers overlapping groups within
this run. Repeatedly testing candidates or choosing groups after inspecting
the outcomes requires a separate validation plan.

**Ranking quality.** The paired bootstrap resamples per-query nDCG changes
with replacement, using 1,000 draws and seed 42 by default. Change these with
`--samples` and `--seed`. Use `--samples 0` to skip intervals. The lower-bound
check requires at least 1,000 draws. These are per-group percentile intervals.
Only the Hit@1 tests use Holm adjustment. Small samples, near-duplicate
queries and incomplete judgments limit both checks. Passing a test alone
cannot establish equivalence. Review the underlying changes using
[`compare`](format.md) on a private machine.

## Add the check to GitHub Actions

After installing RankLens Lab and producing the inputs, append these steps.
The summary runs even if the audit blocks the change.

```yaml
- name: Check retrieval quality
  run: >-
    ranklens-lab audit --queries queries.jsonl --baseline old.jsonl
    --candidate new.jsonl --require payments --min-size 50
    --block-top1-regression --out runs/audit-ci
- name: Show aggregate results
  if: always()
  shell: bash
  run: |
    if test -f runs/audit-ci/summary.md; then
      cat runs/audit-ci/summary.md >> "$GITHUB_STEP_SUMMARY"
    fi
```

Exit **0** means all requested checks passed. Exit **1** means at least one
check failed. Both produce `summary.md` and `audit.json`. Exit **2** indicates
invalid inputs or a command error. Use a fresh output directory per run.
The reports include slice names and aggregate values only. Small groups,
labels and validation errors can still reveal information. Keep private
data and sensitive group names out of public workflows.

## 中文快速上手

在源码目录执行 `python examples/audit.py`，再运行上面的 `ranklens-lab audit`
命令。示例刻意构造了 100 条查询。新方案整体多命中 15 条，但在支付组里只新增
1 条首位命中，却丢了 12 条。命令返回 1 表示发布检查成功拦住了这次退步。

接入自己的数据时，给查询加上 `"slices":["zh","payments"]`。同一条查询会参加
中文组和支付组的评估，在整体统计里只算一次。使用 `--require payments` 防止关键组
漏测，再按业务要求选择质量检查。只指定分组时默认仅检查样本量。

查看 `summary.md` 和 `audit.json`。前者适合代码评审，后者方便自动化处理。
例子中的显著性检验针对首位命中变化，nDCG 置信区间按组单独计算。
准备好三份公开数据集的完整重排分数后，可运行
`python examples/audit.py --study-root runs/study` 对照各领域与整体的变化。
