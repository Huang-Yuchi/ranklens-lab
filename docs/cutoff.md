# Can a cutoff model compete under a shared budget?

[中文结论](#中文结论) · [Study script](../scripts/cutoff.py) · [Per-query decisions](cutoff.csv) · [Intervals and seed results](cutoff.json) · [Component ablations](controlled.md)

The **budget** is three model evaluations per query on average within each
30-query batch. A search that skips reranking can donate its budget to another
query. We ask whether predicting expected gains with ridge regression helps
more than learning a single cutoff or a distribution over cutoffs.

## What we ran

All rows use the same BM25 candidates and frozen MiniLM scores. Each cell gives
test nDCG@10 and actual scored pairs. Choppy values are averages across five
training seeds. The decisions in this study add depth 3 to the actions of
the [component experiment](controlled.md). Scores from the two experiments
need not match. Within a batch the cap is the same, actual expenditure can differ.

| Dataset | Greedy-k (k) | Choppy + budget | Ridge + budget | Ridge − Choppy, paired 95% interval |
|---|---:|---:|---:|---:|
| NFCorpus | .31289 / 576 (2) | .31423 / 963.2 | .31607 / 968 | +.00184 [−.00129, +.00590] |
| SciFact | .66419 / 900 (3) | .67032 / 900 | .68341 / 900 | +.01310 [−.00323, +.02923] |
| FiQA | .24709 / 1944 (3) | .24738 / 1944 | .25087 / 1944 | +.00348 [−.00275, +.01047] |
| ArguAna | .43439 / 4218 (3) | .42560 / 4215.2 | .43614 / 4215 | +.01054 [+.00257, +.01886] |
| SCIDOCS | .15425 / 3000 (3) | .15433 / 3000 | .15469 / 3000 | +.00037 [−.00186, +.00175] |

Ridge had the highest point estimates of these three methods. **No comparison
cleared Holm correction at 0.05** over the ten ridge contrasts. The smallest
adjusted p-value was about .180 on ArguAna versus projected Choppy. The
intervals above are pointwise. They condition on a fixed calibration sample,
five trained networks and one query partition. The first three datasets
use in-domain calibration. ArguAna and SCIDOCS share one model per seed
learned on the three source collections. These are follow-up analyses on
previously inspected test sets.

## Relationship to published methods

The implementation follows the cutoff problem and the effectiveness-only
setting (β = 0) described in [Meng et al., SIGIR 2024, §§3–4](https://arxiv.org/abs/2404.18185).
The transformer uses the learned position features, position-wise prediction
and expected utility loss of [Bahri et al., Choppy, §3](https://arxiv.org/abs/2004.13012).
This is a local adaptation to short lists, discrete depths, frozen pointwise
scoring and a hard shared cap. The papers' datasets, candidate depths, model
sizes and reported results differ. No external checkpoint was fitted to these
test queries.

1. **Greedy-k.** Fit the single best depth by calibration-set mean nDCG@10.
   Resolve ties toward smaller depths. Under the cap, consider skip, 2 and 3.
   The unrestricted variant also considers 5 and 10.
2. **Choppy.** Standardize the first-stage scores using training data. Concatenate
   each score with 15 learned positional coordinates. A single two-head
   Transformer encoder (width 16, feed-forward size 32, ReLU, zero dropout)
   assigns a logit to each rank. Mask padding in attention. Limit the output
   softmax to the available endpoints, with a dedicated skip token and distinct
   clipped depths 2, 3, 5 and 10. Train 40 full-batch CPU steps with Adam
   (learning rate .003) to maximize expected change in nDCG@10. Subtracting
   per-query skip quality leaves its gradient unchanged. Seeds are 42, 11711,
   2026, 109 and 31415.
3. **Shared-cap adaptation.** The ordinary argmax is retained as
   `free_choppy*`. We also select a feasible plan by maximizing the sum of
   selected action probabilities using the exact knapsack planner. Subtract
   each query's skip probability from every alternative. This is a decision
   rule added here. Probabilities of cutoff positions are not expected gains.
4. **Ridge.** Fit one gain model for each of 2, 3, 5 and 10. The same exact
   planner maximizes the sum of predicted gains. Inference uses only first-stage
   inputs. Every method clips at the available pool and treats fewer than two
   documents as a skip. Target full scores are read after all plans are fixed.

**Why keep the unrestricted baselines?** On FiQA, unrestricted Choppy reached
.27219 at a mean of 6,376 scores. Projecting to a budget of 1,944 brought it
to .24738. This is a substantial quality cost. Under a looser limit a different
choice may win. The JSON includes all native decisions, spends and comparisons.

## Reproduce

Prepare the [source data](study.md#reproduce) and the [transfer caches](transfer.md).
Use a local checkout with Python and PyTorch installed. Run from its root.

```sh
python -m pip install ".[router,dev]"
python scripts/cutoff.py --sources runs/study --targets runs/heldout --out runs/cutoff
python -m pytest -q tests/test_cutoff.py
```

Each source has `dev` and `test` directories. Each target is its own test
directory. Every split supplies `queries.jsonl`, `bm25.jsonl` and `full.jsonl`.
The output CSV has anonymized query indices, the five offline outcomes and
chosen depths. The tests reconstruct the reference scores and check every cap
without requiring raw documents. Each whole-batch comparison uses the same
8,000 bootstrap draws and paired sign-flip procedure as the
[controlled protocol](controlled.md), with a separate family of ten tests.

## 中文结论

统一每批最多 30 个问题、平均每题最多打分三次后，岭回归方案在五个数据集上的
nDCG@10 点估计都高于两种适配基线。十项比较做 Holm 校正后，均未达到 0.05
阈值。这些数据支持保留轻量默认方案，仍没有足够证据断言它普遍优于已有研究方法。

Greedy-k 从校准集选取固定深度。Choppy 用 Transformer 读取首轮分数序列，预测
截断位置的概率。为满足批次硬预算，我们另外用动态规划选择合规组合，因此表中的
Choppy 属于本项目的适配版本。文件里同时保留未限制预算的原始决策，方便区分
模型本身和预算限制带来的影响。
