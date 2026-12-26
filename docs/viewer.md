# Inspect a retrieval report in your browser

[Open the viewer](viewer.html) · [中文说明](#中文说明) · [Blind review](review.md)

A better average can hide real losses. In the built-in example, the candidate
gains four hits and loses two. Open **Lost hits**. Both cases drop from
1.0 to 0.0 nDCG@1, but they call for different decisions.

| Query | First labeled positive | New top result | Next check |
| --- | --- | --- | --- |
| `lr` | #1 → #2 | Unjudged | Review the passage before changing the model |
| `cache` | #1 → #3 | Grade 0 | Check why an explicitly irrelevant document moved up |

Change **Cutoff K** from 1 to 2 and select **Lost hits** again. Only
`cache` remains. The learning-rate question recovered a hit, but its first
labeled positive still moved down one place. Compare MRR to see that change.

## Bring your own run

1. Generate `report.json` from [your judgments and rankings](format.md).
   Open the viewer and drag in that single file. Look for **Local file**.
2. Choose a metric. Select a contribution bar or a hit status to narrow
   the list. Search by query text, query ID or ranked document ID.
3. Use **Export IDs** for a JSON array of query IDs in the current sort order.
   The export includes every matching page. It omits query text and scores.
4. Select **Clear file** to switch back to the nine authored demo queries.

```sh
ranklens-lab compare --queries queries.jsonl --baseline old.jsonl --candidate new.jsonl -k 10 --out runs/change
```

The file to open is `runs/change/report.json`. To try this without existing
data, run `ranklens-lab demo --out runs/example` and open
`runs/example/report.json`. To inspect **passage text** and label documents,
use the corresponding `index.html` produced with a corpus.

## How to read the chart

- Every bar sums the per-query metric differences in one Hit@K group, then
  divides by the number of queries with any positive judgment in the entire
  report. The three bars add up to the displayed change before rounding.
  Both misses contribute zero. Queries without positives are excluded.
- Changing filters or searching narrows the review list. The summary always
  describes the whole report. The diagram connects identical IDs in the
  first eight positions. Color marks a positive document that moved.
- Changing K recomputes all five metrics on the saved rankings using the same judgments.
  A truncated run cannot recover unseen results. Only the original K shows
  the report’s paired confidence interval, if present. Evaluate a new K on
  independent data before using it for a release decision.

## File handling

The viewer reads a single UTF-8 RankLens v1 report up to 12 MiB and 10,000
queries. It checks query and document IDs, grades, ranking metrics, status
counts and interval bounds. A rejected file leaves the previous view open.
Use the CLI to validate the original inputs and compute intervals.

The page processes files in memory. It has no analytics, upload endpoint or
browser storage. For disconnected use, open [viewer.html](viewer.html) locally.
You can also create a standalone copy with
`ranklens-lab viewer --output runs/viewer.html`. Reports and exported IDs can contain sensitive information.
Keep them out of public repositories.

## 中文说明

[打开中文查看器](viewer.html)。首次打开时显示 9 条自编示例。点击「丢失命中」，比较两条从 1 分降到 0 分的结果。

- **学习率问题**的首个正例从第一名移到了第二名。新首位文档缺少标注，需要先看原文再判断。
- **清缓存问题**的首个正例从第一名移到了第三名。新首位文档已标注为不相关，值得排查排序原因。

把截断位置 K 从 1 改为 2，再次点击「丢失命中」，只剩下清缓存问题。切换到 MRR，可以看到排名下降的影响。图条显示每组对总体均分变化的贡献，分母为所有含正例的查询数。筛选和搜索只影响下方的问题列表。改动 K 后按已有排名重新计分，原置信区间只在恢复原值后显示。

运行上面的 `compare` 命令，把生成的 `runs/change/report.json` 拖入页面。也可以直接打开 [viewer.html](viewer.html) 离线使用，或运行 `ranklens-lab viewer --output runs/viewer.html` 生成单文件版。文件上限为 12 MiB、10,000 条查询。数据在浏览器内存中处理。点击「导出查询 ID」会按当前顺序导出所有符合条件的查询编号，包含其他分页。请妥善保管报告及导出的 ID。

[![中文查看器示例](viewer-zh.png)](viewer.html)
