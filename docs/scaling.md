# A hard pair budget for large batches

[中文快速上手](#中文快速上手) · [Measured times](#measurements) · [Reproduce](#reproduce) · [Algorithm](#why-the-bound-holds)

A queue of 100,000 requests with 300,000 pairs to spend would give a
straightforward exact dynamic program up to 30 billion query–budget states.
The bounded planner sorts candidate upgrades and keeps a small repair table.
It exposes how much **predicted** gain could still be left on the table.

On the [three BEIR collections](study.md), both solvers made exactly the same
1,271 depth decisions at an average cap of three pairs. A separate synthetic
queue of 100,000 requests took 1.51 seconds to **plan** on a laptop.

## Run it

Follow [the calibration example](routing.md#train-plan-and-run) to prepare
`router.json`, queries and first-stage scores. Add `--solver bounded` to
any `route` command. The default `--solver exact` remains available for
small queues and reference comparisons.

```sh
ranklens-lab route --router router.json --queries test/queries.jsonl --baseline test/bm25.jsonl --budget 600 --solver bounded --plan-only --output plan.jsonl
```

The first line of standard output is a JSON certificate, followed by a
human-readable allocation summary. The separate JSONL file contains one
chosen depth per query.

| CLI field | Python equivalent | Interpretation |
| --- | --- | --- |
| `solver` | — | `bounded` |
| `forecast_sum` | `result.gain` | Sum of predicted gains for the selected depths |
| `upper_bound` | `result.upper_bound` | Upper bound on the largest achievable sum |
| `max_forecast_regret` | `result.gap` | Maximum possible loss against the best integer plan |
| `spent` | `result.spent` | Number of planned pairs |
| `budget` | `budget` argument | Hard limit on the sum of all depths |
| `budget_unit` | Chosen cost model | `pairs` by default or `tokens` with [token lengths](tokens.md) |

For a minimal Python example, use a hand-written forecast of nDCG changes.

```python
from ranklens_lab.scalable import allocate_bounded

predictions = {
    "a": {0: 0.0, 3: 0.60},
    "b": {0: 0.0, 2: 0.35},
    "c": {0: 0.0, 2: 0.35},
}
result = allocate_bounded(predictions, budget=4)
assert result.plan == {"a": 0, "b": 2, "c": 2}
assert result.spent == 4
print(round(result.gain, 3), round(result.upper_bound, 3), round(result.gap, 3))
# 0.7 0.775 0.075
```

Query **a** offers the highest gain per pair. Taking it leaves only one
pair unused, too little for either remaining query. The repair step recovers
the better choice **b + c**. The fractional optimum can buy **a** and half
of **b**. Here the upper bound exceeds the true integer optimum, so even
an optimal plan can have a positive gap.

For real data, pass the output of `ranklens_lab.routing.predict` in place
of `predictions`. Pass `result.plan` to `routing.execute` or `routing.replay`.
The certificate applies to that fixed gain table. Check actual ranking
quality separately with held-out judgments.

## Measurements

Windows, Intel Core i9-13900HX, CPython 3.12.6. Each entry is the median
of five calls after one warm-up, using the same gain table for both
solvers. The timer covers allocation including validation, certificate
calculation and repair where applicable. It excludes prediction, model
inference, disk I/O and replay. Shared laptop load can affect these
measurements. [Individual measurements and gains](scaling.json) are included.

| Dataset | Queries | Pair cap | Exact DP | Bounded | Differing depths | Replayed nDCG@10 for both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact | 300 | 900 | 20.91 ms | 2.96 ms | 0 | 0.6834 |
| NFCorpus | 323 | 969 | 36.52 ms | 5.62 ms | 0 | 0.3168 |
| FiQA | 648 | 1,944 | 233.84 ms | 6.96 ms | 0 | 0.2503 |

All three cases used the independently calibrated [benchmark routers](study.md).
On NFCorpus, the mean predicted gap was at most 0.000000365. SciFact and
FiQA reached the fractional bound. Equality on these three batches leaves
other deployments and budgets open.

| Synthetic queries | Pair cap | Exact DP | Bounded | Reported gap per query |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3,000 | 389.14 ms | 11.84 ms | 5.67 × 10⁻⁷ |
| 10,000 | 30,000 | — | 117.28 ms | 3.28 × 10⁻⁹ |
| 100,000 | 300,000 | — | 1,510.97 ms | 0 |

Synthetic tables use seed 42 and independently drawn uniform gains for
depths 2, 5 and 10 in the ranges [−0.05, 0.10], [−0.05, 0.20] and
[−0.05, 0.30]. These rows measure the optimizer alone. The two larger
workloads omit exact DP because they exceed its state limits. They provide
no evidence about real-world retrieval quality or service throughput.

## Reproduce

From a checkout with the package installed, run a CPU-only benchmark.
The first command needs no data or optional dependencies.

```sh
python scripts/scale.py --output runs/scale-synthetic.json
```

To include all three held-out collections, follow the [score cache steps](study.md#reproduce)
through `prepare_study.py` for all three datasets. Then run the following.

```sh
python scripts/scale.py --runs runs/study --repeats 5 --output runs/scale.json
```

The script refits the routers using calibration data only. It passes the
same predictions to both solvers, counts changed depths and replays both
plans using the cached scores.

## Why the bound holds

Let each query $i$ have a finite set of prefix depths $d$ with predicted
gain $g_i(d)$ relative to its first-stage ranking. Depth zero is always
available with zero gain. The objective is to maximize the sum of predicted
gains subject to a total pair cap $B$. For any price $p \ge 0$, a feasible
integer assignment has total gain at most

$$
U(p) = pB + \sum_i \max_{d \le B} \left(g_i(d) - pd\right).
$$

This follows by subtracting $pd$ from every selected gain and adding back
at most $pB$.

1. Remove actions that individually exceed the budget or are dominated
   by a cheaper action. Construct the upper concave envelope of each query's
   remaining cost–gain points. Each segment represents a marginal gain per
   additional pair.
2. Sort segments by decreasing slope. Slopes within one query decrease
   strictly, so taking a prefix of this list always respects prerequisites.
   A stable sort with queries ordered by ID fixes ties.
3. Take whole segments until the next would exceed the budget. Use its slope
   as $p$, or zero if all segments fit. Every selected endpoint maximizes
   $g_i(d)-pd$. Spending the remainder on a fraction of this next segment
   attains $U(p)$ in the linear relaxation.
4. Keep only whole segments. Around the cutoff, solve a small integer DP
   on at most 32 affected queries if their available budget is at most
   256 pairs. This also considers actions below the envelope. Finally try
   the best single affordable upgrade across the entire queue.

Dropping one fractional segment loses less than its full gain. Repair can
only improve or preserve the integer objective. As each positive gain is at
most one, **the mean predicted regret is below 1/N** for a nonempty queue
of $N$ queries before output rounding. The actual returned `gap / N` often
gives a tighter guarantee. This is an additive guarantee. A small sum of
predicted gains can still have a large relative gap.

The implementation uses integer ratios of the supplied binary floating-point
values for slope comparisons, totals and the dual calculation. `upper_bound`
and `gap` round outward independently. Subtracting the displayed floats can
introduce rounding error. Use `gap` directly. The displayed `price` is the
cutoff slope in predicted gain per pair.

With $A$ total actions including skips, the planner uses $O(A \log A)$
comparisons and $O(A)$ storage, plus a fixed-size repair table. The
[tests](../tests/test_scalable.py) independently enumerate small integer
optima and minimize the dual across all possible breakpoints. A larger
counterexample illustrates a budget where repair misses the integer optimum.

## 中文快速上手

如果精确动态规划因为批次过大而触发限制，在已有的 `ranklens-lab route`
命令上加 `--solver bounded` 即可。仍然可以先用 `--plan-only` 检查每个问题的
重排深度，不需要调用重排模型。

算法先按每次额外打分的预计收益排序，在预算截止处取整，再用小规模动态规划
尝试补回损失。返回的 `spent` 保证不超过预算。用命令行首行 JSON 的
`max_forecast_regret` 或 Python 结果中的 `gap` 除以问题数，可以得到
这批查询平均每题在**预测收益**上最多损失多少。即使这个值是零，实际效果
仍然取决于预测是否准确，需要在独立测试集上核对。

在原有三个 BEIR 测试集上，预算上限为平均每题打分 3 次。两种求解器对 1,271
道题逐一给出了相同的重排深度。FiQA 的规划耗时中位数从 233.84 毫秒降至
6.96 毫秒。另一次 10 万条合成查询的规划耗时中位数为 1.51 秒。这些时间
只涵盖分配预算，完整流程还需计入检索、预测和模型推理。
