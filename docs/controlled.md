# Which part of the routing policy helps?

[Interactive comparison](comparison.html) · [Explore the 50 comparisons](https://huang-yuchi.github.io/ranklens-lab/comparison.html?lang=en) · [中文结果](#中文结果) · [Batch decisions](controlled.csv) · [All scores and uncertainty](controlled.json) · [Experiment code](../scripts/controlled.py)

**Keep ridge as the starting point.** Under the same cap, the mean of five
MLP runs was slightly below ridge on each of five collections. All paired
95% intervals for that comparison include zero. There is no evidence here
to pay for a more complex predictor. There is also no evidence of equivalence.

## Compare models on identical queues

The table reports nDCG@10 using each model's own exact dynamic program.
The last column gives actual pair counts, with the MLP counts averaged over
seeds. The cap is shared. Individual plans can leave capacity unused.

| Dataset | Calibration rows | Test queries | Ridge | MLP mean ± seed SD | MLP − ridge, paired 95% interval | Pairs, ridge / MLP |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| NFCorpus | 284 | 323 | .31607 | .31588 ± .00004 | −.00018 [−.00101, +.00065] | 968 / 962.4 |
| SciFact | 807 | 300 | .68341 | .67743 ± .00459 | −.00598 [−.01318, +.00056] | 900 / 900 |
| FiQA | 500 | 648 | .25085 | .25071 ± .00073 | −.00015 [−.00215, +.00178] | 1,943 / 1,944 |
| ArguAna | 1,591 pooled | 1,406 | .43614 | .43554 ± .00022 | −.00060 [−.00439, +.00312] | 4,215 / 4,215 |
| SCIDOCS | 1,591 pooled | 1,000 | .15455 | .15439 ± .00020 | −.00016 [−.00078, +.00041] | 3,000 / 3,000 |

These are **124 batches of up to 30 queries**, including the short final
batches. This changes the first three queues from the [collection-wide
study](study.md). For the two transfer collections, the ridge decisions
are identical to the [transfer experiment](transfer.md), query by query.
In particular the SciFact MLP score varies from .67363 to .68470. Reporting
the best seed would reverse the impression given by the mean.

## Hold actual spending fixed

At a cap of 90 scores for 30 full candidate lists, the binary policies
must choose nine lists to rerank completely. The flexible policies can
split the same 90 credits across more queries. We apply that constraint
**within every batch**, even when no available action has a positive
prediction. These forced-spend policies are diagnostic.

| Dataset | Pairs per method | Small gap first, 0/10 | Ridge, 0/10 | Ridge, 0/2/5/10 | MLP, 0/10 | MLP, 0/2/5/10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NFCorpus | 960 | .31481 | .31615 | .31616 | .31566 | .31588 |
| SciFact | 900 | .67623 | .67382 | .68341 | .67597 | .67743 |
| FiQA | 1,940 | .24780 | .24594 | .25085 | .24430 | .25080 |
| ArguAna | 4,210 | .42690 | .42654 | .43614 | .42643 | .43556 |
| SCIDOCS | 3,000 | .15532 | .15591 | .15455 | .15608 | .15439 |

**ArguAna illustrates the distinction.** With only two actions, switching
from gap priority to ridge changes nDCG by −.00036. Keeping ridge and
allowing intermediate depths changes it by +.00960. The latter difference
has a pointwise interval of [+.00354, +.01581] and a Holm-adjusted
paired swap p-value of .262. SCIDOCS changes in the opposite direction
when intermediate depths are allowed (−.00135). This is an exploratory
signal about flexibility, too weak for a general claim.

### Check whether assigning the right depths matters

Take each model's original DP plan. Within a batch and a group of queries
with identical feasible depths, reassign its longest prefixes to the
smallest BM25 top-two gaps. For example, a plan of 10, 0 and 5 always
uses one of each depth after reassignment. This preserves every group's
actual cost and depth histogram. The gap method inherits the model's
depth mix here, so it is a control for query assignment only.

We also compare DP to a simple greedy planner that ranks positive
actions by predicted gain per pair, locks a query at its first affordable
choice and stops when no action fits. Both see the same predictions and
cap. Spending can differ. Greater predicted gain need not improve nDCG.

| Dataset | Ridge DP − reassigned | MLP DP − reassigned | Ridge DP − greedy | MLP DP − greedy |
| --- | ---: | ---: | ---: | ---: |
| NFCorpus | −.00142 | +.00027 | +.00105 | +.00147 |
| SciFact | +.00852 | −.00048 | +.00242 | +.00636 |
| FiQA | +.00131 | +.00216 | −.00159 | +.00101 |
| ArguAna | +.00504 | +.00161 | −.00130 | −.00350 |
| SCIDOCS | −.00027 | +.00043 | +.00091 | +.00103 |

## Protocol and limits

1. Reuse the frozen MiniLM-L6-v2 score cache and first-stage BM25 top ten.
   Training uses each source's own calibration split, then a single pooled
   calibration fit per predictor for both target domains. Normalized text
   overlap checks remain active. No target labels or target reranker scores
   enter planning. Already inspected test sets make this a post hoc study.
2. Fit ridge with penalty 20 and a [shared tanh MLP](mlp.md) on the same
   seven features and per-depth changes in nDCG. Use 16 hidden units, 120
   full-batch Adam steps, learning rate .01 and L2 penalty .001, with seeds
   42, 11711, 2026, 109 and 31415. Each seed plans separately. Average its
   realized quality and spend, with sample SD across seed scores. Different
   regularization and optimization are part of these training recipes.
3. Sort query IDs and shuffle with Python seed 42 per dataset. At most three
   pair scores per query on average can be used within each batch. Native
   plans clip requested prefixes to the pool length and skip pools shorter
   than two. For the exact-spend comparison, only full pools can act. Spend
   ten times the smaller of the number of full pools and the integer part
   of the batch cap divided by ten. The 79 shorter NFCorpus queries keep
   their original rankings and count in the mean. Other datasets have
   full pools throughout. Binary methods sort by ascending gap or descending
   predicted gain for ten with query ID tie-breaking. Flexible methods
   maximize forecast gain under the same exact spend.
4. Compute paired differences in query-weighted mean nDCG. Average MLP
   outcomes across seeds within each batch before inference. Draw 8,000
   paired bootstrap samples of whole batches with replacement, seed 42.
   Divide each sampled sum by the sampled query count. The 95% percentile
   intervals are pointwise, conditional on these fits and one partition.
   Some collections have only 10 or 11 batches, limiting precision.
5. Test two-sided differences by swapping policy labels for whole batches
   under the assumption that their paired outcomes are exchangeable.
   Enumerate signs for up to 14 nonzero batch differences. Otherwise use
   16,383 random sign vectors at seed 42 and a plus-one correction. Apply
   Holm's procedure jointly to 10 comparisons per dataset across five
   datasets. **None of 50 comparisons clears the adjusted .05 threshold.**
   The bootstrap intervals and adjusted tests answer different questions.

## Reproduce

Install the source checkout and prepare the [three source caches](study.md#reproduce)
and [two target caches](transfer.md#reproduce). The following run uses the
local cache only. Training ran on CPU with Python 3.13 and PyTorch 2.12.0,
one intra-op thread. Small numerical changes across platforms can affect
close decisions. No latency or answer-quality claims are inferred.

```sh
python -m pip install -e ".[neural,dev]"
python scripts/controlled.py --sources runs/study --targets runs/heldout --out runs/controlled
python -m pytest -q tests/test_controlled.py
```

The script writes `controlled.csv` and `controlled.json` to the specified
output directory. Compare the reported ledger hash with the [reference](controlled.json).
The tests verify the reference ledger without downloading a checkpoint.
CSV rows carry an anonymous index, batch number, candidate count and the
four nDCG outcomes for the requested prefixes, clipped as above. The final
31 columns are chosen depths. The JSON contains scores, actual counts,
training-seed variation, individual seeds and all statistical comparisons.

Open [comparison.html](comparison.html) directly from disk to explore all
50 effects and inspect a single batch at a time. It embeds the summary and
each policy's anonymous decisions. Run `python scripts/comparison_page.py`
to refresh that file from the two reference ledgers in `docs/`. With
Playwright and Chrome installed, `python scripts/comparison_page.py --check --channel chrome`
checks both languages and each comparison in an offline browser.

## 中文结果

直接打开[交互对照报告](https://huang-yuchi.github.io/ranklens-lab/comparison.html?lang=zh)，选择数据集和对照方法。下方每格对应一个问题，
数字表示为它打分的文档数。切换批次可以查看每次调整具体影响了哪些问题。

**建议默认保留岭回归，MLP 用作可选对照。** 这次用同样的七个特征，分别训练
4 个岭回归模型和 20 个神经网络，在 3,677 条测试查询上回放。每批最多 30 条，
每题平均最多打分 3 次。五个数据集上，MLP 的五次训练平均分都略低于岭回归，
差值的配对 95% 区间都跨零。SciFact 上单次 MLP 最高分为 0.68470，
五次均值为 0.67743，岭回归为 0.68341。

最有信息量的对照来自 ArguAna。每个方案实际都用 4,210 次打分。只允许跳过
或重排十篇时，分差规则与岭回归分别得到 0.42690 和 0.42654。保持预测器和
实际开销不变，加入重排两篇、五篇的选项后，岭回归得到 0.43614。
SCIDOCS 上同样的改动使分数下降了 0.00135。把每批各个重排深度的使用次数也
固定，再按分差重新分配，可以单独检查“把深度分给谁”是否有用。

这些测试集此前已经用过，本轮属于探索性分析。按整批查询配对重采样，
并对 50 个比较统一进行 Holm 校正后，没有一项达到 0.05 的显著性阈值。
上线前应先在业务数据上比较分差规则、岭回归和 MLP，再决定是否值得增加模型复杂度。
