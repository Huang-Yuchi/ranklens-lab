# Spend a fixed reranking budget across queries

[中文快速上手](#中文快速上手) · [Python example](#a-four-query-example) · [Method](#what-the-router-learns) · [Validation](#how-to-evaluate-it)

A batch of 300 queries with ten candidates each costs 3,000 query–document
scores to rerank in full. With only 600 scores available, you could give two
to every query. Or you could keep some rankings unchanged and spend five or
ten on harder queries. RankLens learns which prefixes have helped on a
separate calibration set. It then selects one action per query under a hard
cap on the total number of pairs.

**The router needs only query text and first-stage scores at decision time.**
It works with a frozen pointwise scorer such as a cross-encoder. The initial
retriever still determines the candidate pool. Missing evidence cannot be
recovered by reordering.

For a large queue, [bound the planning error](scaling.md) with
`--solver bounded`. For variable passage lengths, [price each prefix in
tokens](tokens.md). For concurrent application requests, use the
[async microbatcher](streaming.md). The default exact planner still accepts
the original pair-budget inputs.

## Train, plan and run

Use separate data for fitting the scorer, calibrating the router and measuring
the final result. See the [JSONL contract](format.md) and [training guide](training.md).

1. Save a baseline run with descending scores. Score every candidate in the same
   pool with your frozen reranker on the calibration split. Keep the full scores
   and their document IDs. Enable the appropriate optional dependency if you use
   a neural model.

   ```sh
   ranklens-lab rerank --queries dev/queries.jsonl --corpus corpus.jsonl --run dev/bm25.jsonl --model ./checkpoint --depth 10 --output dev/full.jsonl
   ranklens-lab fit-router --queries dev/queries.jsonl --baseline dev/bm25.jsonl --scored dev/full.jsonl --depths 2 5 10 --alpha 20 -k 10 --output router.json
   ```

   This example assumes a maximum of ten candidates per query. Increase
   `--depth` to cover the entire saved pool if yours is larger. Calibration
   queries need graded judgments. The router rejects partial scores and
   candidate IDs that differ between first-stage and fully scored runs.

2. Decide the budget in advance. Inspect the allocation without loading a
   reranker or providing test labels.

   ```sh
   ranklens-lab route --router router.json --queries test/queries.jsonl --baseline test/bm25.jsonl --budget 600 --plan-only --output plan.jsonl
   ```

   Each line of the plan contains `id`, `depth` and `predicted_delta`. The
   delta estimates the change in nDCG at the cutoff stored in the model.

3. **Run the chosen prefixes** with the same scorer. The output is a normal run
   that can go straight into the comparison report. The comparison step needs
   judgments even if the routing step ran without them.

   ```sh
   ranklens-lab route --router router.json --queries test/queries.jsonl --baseline test/bm25.jsonl --budget 600 --model ./checkpoint --corpus corpus.jsonl --output routed.jsonl
   ranklens-lab compare --queries test/queries.jsonl --baseline test/bm25.jsonl --candidate routed.jsonl --corpus corpus.jsonl -k 10 --out runs/routed
   ```

4. For **offline replay** with an existing fully scored test run, replace the
   model and corpus arguments with `--scored`. This lets you evaluate several
   predeclared budgets without repeated inference. The replay uses scores
   only after the plan is fixed. Its pair count is a simulated cost. It omits
   timings because the full scores were computed earlier.

   ```sh
   ranklens-lab route --router router.json --queries test/queries.jsonl --baseline test/bm25.jsonl --budget 600 --scored test/full.jsonl --output replay.jsonl
   ```

For offline inference, add `--pack --batch-size 16` to the **model** command
in step 3. RankLens groups the selected pairs across queries by their combined
character count as a proxy for token length. Only the chosen documents are
scored. Shared batches omit per-query latency because several queries can
share a single forward pass. Measure the whole job including the planner.
Python users can pass `pack_size=16` to `execute`. Use a pointwise scorer
whose score for one pair is independent of the other pairs in its batch.

The [interactive study](https://huang-yuchi.github.io/ranklens-lab/lab.html)
shows where this policy works and where simpler alternatives win.

## A four-query example

This synthetic example runs with the standard installation. Two calibration
queries teach opposite effects. A tiny lookup stands in for the reranker.
The budget permits one batch of two query–document pairs.

```python
from ranklens_lab.routing import execute, fit_router, plan, predict

dev = [
    {"id": "a", "query": "delivery", "qrels": {"B": 1}},
    {"id": "b", "query": "refund", "qrels": {"A": 1}},
]
first = [
    {"id": "a", "ranking": ["A", "B"], "scores": [5, 5]},
    {"id": "b", "ranking": ["A", "B"], "scores": [9, 1]},
]
full = [{"id": row["id"], "ranking": ["B", "A"], "scores": [2, 1]} for row in first]
router = fit_router(dev, first, full, depths=[2], k=1)
batch = {"c": "shipping", "d": "returns"}
base = [dict(first[0], id="c"), dict(first[1], id="d")]
gains = predict(router, batch, base)
chosen = plan(router, batch, base, budget=2)
assert gains["c"][2] > 0 > gains["d"][2]
assert chosen == {"c": 2, "d": 0}

calls = []


def scorer(pairs):
    calls.extend(pairs)
    return [float("delivery" in text) for _, text in pairs]


docs = {"A": "Refund policy", "B": "International delivery"}
result = execute(docs, batch, base, scorer, chosen)
assert len(calls) == 2
assert [row["ranking"][0] for row in result] == ["B", "A"]
```

The model is a JSON-compatible dictionary. `predict` exposes the estimated
gain for each feasible prefix. To evaluate another pair cap on the same
batch, reuse that table with `allocate(gains, budget=...)`. The resulting
plan maps each query ID to its actual number of scored pairs. Use
`replay(base, fully_scored, chosen)` for offline comparisons.

## What the router learns

For each calibration query and depth, stably sort the baseline prefix by
reranker score, leaving the tail untouched. The training target is the
**change** in graded nDCG at the chosen cutoff. The ideal ranking uses all
judged documents, including those absent from the pool. An answerable
query whose positives were never retrieved has zero gain at every depth.
A query with no positive judgments has undefined nDCG and is excluded from
the fit. Empty or single-item runs are always skipped.

For descending scores `s1, s2, …, sn`, let `g = s1 − s2` and `r = s1 − sn`.
Seven inputs summarize the query and its initial ranking.

| Input | Definition |
| --- | --- |
| Query length | `log(1 + number of tokens)`, using the built-in tokenizer |
| Top score | `asinh(s1)` |
| Gap | `log(1 + g)` |
| Relative gap | `g / max(1, abs(s1), abs(s2))` |
| Share of score range | `g / r`, zero for constant scores |
| Score range | `log(1 + r)` |
| Top surprisal | `log(sum(exp(si − s1)))`, large when several candidates compete |

The router standardizes each column using the calibration mean and population
standard deviation. Constant columns use scale one. For each depth it fits
an unpenalized intercept and ridge weights, minimizing **sum** of squared
residuals plus `alpha × sum(weight²)`. All heads share one Cholesky
factorization. The JSON fields `features`, `mean`, `scale` and each head's
`weights` use the same order. Heads follow ascending `depths`.

At inference, each standardized value is clipped to ±5 and the final gain
to [−1, 1]. These predictions are estimates of metric changes. They do
not supply calibrated probabilities. Changing the retriever, score scale,
candidate depth, domain or reranker can change the learned relationship.
Recalibrate when those conditions change.

## How the budget is enforced

Each action has one integer cost and one estimated gain. Skipping costs
zero and predicts zero gain. A depth that exceeds a short list is clipped to
the candidate count. If several depths would score the same short list, use
the shallowest such head. Ignore actions that cost more without improving
on a cheaper alternative.

This is a multiple-choice knapsack problem. For each exact spend `b` the
solver keeps the best sum of predicted gains after query `i`.

```text
V(0, 0) = 0
V(0, b > 0) = -infinity
V(i, b) = max over feasible d of V(i - 1, b - d) + gain(i, d)
```

For example, one action costing three pairs might predict a gain of 0.60.
Two other queries each offer 0.35 at cost two. Choosing by gain per pair
would spend three of four pairs. The exact plan spends four and predicts
0.70. **Optimality applies to the predicted objective.** Actual nDCG can
decrease if the forecasts are wrong.

The cap is an upper bound. Ties favor lower total spend. Query IDs are
processed in sorted order and the cheaper current action wins any remaining
tie. Reranker ties keep the original first-stage order. Partial prefixes omit
the mixed-scale `scores` field, and every output includes `scored_pairs`.

For `N` active queries, at most `A` remaining actions each and normalized
budget `B` (divide by the greatest common divisor of action costs), the
worst case takes `O(N × A × B)` time, two score rows and up to `N × (B + 1)`
bytes of traceback choices. If all best actions fit, the solver skips the
table. Otherwise it rejects more than 250,000 normalized units, 24 million
traceback cells or 80 million estimated transitions. Use smaller batches
with their own caps when necessary. Their combined optimum may differ from a
single global solution.

## How to evaluate it

- Hold out whole question groups. The model stores SHA-256 fingerprints of
  calibration IDs and of question text after NFKC, case folding and whitespace
  normalization. IDs cannot repeat. Matching text is also rejected by default,
  even under a new ID. Only for recurring live traffic, Python callers may use
  `allow_text_overlap=True` in `plan` or `predict`. Keep the default for evaluation.
  Fingerprints do not detect paraphrases or anonymize predictable text. Treat
  model files as sensitive if the calibration data is private.
- Decide which cutoffs and budgets to measure before opening test labels.
  Compare the unchanged baseline, fixed prefixes, a [margin gate](benchmark.md)
  and a frozen full reranker. Report **actual pairs spent** for each policy.
  Compare to a fixed-depth baseline under the same cap when one exists.
- Inspect first-place gains and losses in addition to nDCG. For a fixed batch
  and realized plan, paired intervals describe that set of query outcomes.
  A different batch can change which questions receive the budget. To assess
  that variability, repeat planning across independently formed batches.
- Verify replay against live scoring on a sample. A listwise model can change
  its scores when neighbors are removed, invalidating prefix replay. Pair
  counts alone do not establish latency or throughput. Live `rerank_ms`
  excludes model loading and batch planning. When available, `latency_ms`
  adds the saved first-stage latency to the reranking time.

## 中文快速上手

假设有 300 个问题，每个问题召回 10 个候选段落，但只允许交叉编码器打分 600 对。
固定策略会给每题两个名额。预算路由器先用独立校准集学习“重排前几名可能提高多少
nDCG”，再为整批问题分配名额。有些问题保留原顺序，有些可以重排前五或前十。
若预计继续重排会使指标下降，允许剩余预算不用完。

1. 冻结排序模型，在校准集上为每个候选完整打分。用上面的 `fit-router` 命令拟合路由器。
2. 另取测试问题和首轮排名，运行 `route --plan-only` 查看分配。生成计划无需测试标签。
3. `route --model` 只给选中的前缀实际打分。已有全量打分文件时可用
   `route --scored` 离线回放。回放只能估算打分对数，不能测量真实耗时。
4. 用 `compare` 查看逐题变化。按相同预算与固定深度、分差阈值策略比较，同时记录
   实际消耗。不要用测试结果反复挑选深度或调整正则化强度。

路由器只能在召回的候选中调整顺序。若正确证据根本没有进入候选池，先排查检索。
动态规划保证在指定上限内最大化**预测收益**，实际指标仍需在保留集验证。
大批量任务可使用[快速求解器](scaling.md)，按长度计费时可采用
[token 预算](tokens.md)，多个请求需要共享预算时可使用[异步接口](streaming.md)。
