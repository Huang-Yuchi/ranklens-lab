# Can a frozen reranking policy transfer?

[Results dashboard](results.html) · [Fixed design](transfer-protocol.md) · [Batch ledger](transfer.csv) · [Raw results](transfer.json) · [中文说明](#中文说明)

On **ArguAna** the transferred policy outperformed prioritizing the smallest
first-stage score gap in the main run. Its difference from a fixed three
scores per query remained uncertain. On **SCIDOCS** both intervals include zero. The simple gap rule had the higher point estimate.

We calibrated one router on **1,591 eligible examples** pooled from the three
source collections, then froze it. No ArguAna or SCIDOCS judgments entered
training. Here “unseen” refers to the policy calibration, with no assertion
about pretraining overlap of the frozen cross-encoder.

## What is being tested?

The [initial study](study.md) fitted a router per collection. Here we ask
whether one model works in a different collection without local calibration.
Each queue of 30 shares up to 90 pair scores. The last, shorter queue gets
three times its actual size. The main partition uses seed 42. We also
reshuffle with seeds 0–29. The same queries recur across shuffles.

| nDCG@10 | BM25 | Fixed 3 | Random | Gap first | Transfer | Full | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ArguAna | 0.4114 | 0.4344 | 0.4241 | 0.4269 | 0.4361 | 0.4558 | 0.5311 |
| SCIDOCS | 0.1524 | 0.1543 | 0.1533 | 0.1553 | 0.1546 | 0.1589 | 0.1736 |

| Actual pairs | Cap | Fixed 3 | Random | Gap first | Transfer | Full | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ArguAna | 4218 | 4218 | 4210 | 4210 | 4215 | 14060 | 3016 |
| SCIDOCS | 3000 | 3000 | 3000 | 3000 | 3000 | 10000 | 1794 |

The hindsight policy can inspect test labels to select depths of 0, 2, 5 or 10.
It is a diagnostic upper bound for those specific actions. Fixed 3 uses
another action. Full reranking is unconstrained. Random and gap first choose
whole candidate pools while they fit. The router can keep budget unused.

## How much evidence supports each comparison?

| Collection | Reference | Transfer − reference | Paired interval |
| --- | --- | ---: | ---: |
| ArguAna | Fixed 3 | +0.0018 | [-0.0084, +0.0116] |
| ArguAna | Gap first | +0.0092 | [+0.0013, +0.0183] |
| SCIDOCS | Fixed 3 | +0.0003 | [-0.0027, +0.0033] |
| SCIDOCS | Gap first | -0.0008 | [-0.0032, +0.0019] |

We use **98.75%** percentile intervals across four prespecified comparisons.
Resampling batches preserves dependence between queries competing for the
same budget. Each of the 8,000 bootstrap draws takes whole batches with
replacement, dividing the total difference by the actual resampled query count.
The Bonferroni allocation targets 95% family coverage. Percentile bootstrap
coverage is approximate. These intervals condition on the fitted model and
batch composition. They cannot establish that two policies are equivalent.

| 30 shuffles | Transfer mean [min, max] | Gap mean [min, max] | Transfer above gap |
| --- | ---: | ---: | ---: |
| ArguAna | 0.4361 [0.4342, 0.4387] | 0.4274 [0.4243, 0.4318] | 30/30 |
| SCIDOCS | 0.1541 [0.1532, 0.1548] | 0.1552 [0.1537, 0.1565] | 1/30 |

For ArguAna we excluded a self-match from 1,298 retrieved lists before
taking the first ten documents. Five positive judgments refer to missing
documents in the official archive. We kept all five queries and their
judgments. A relevant passage outside the pool gets no credit.

## Independent metric check

We reconstructed each chosen prefix from the saved pair scores with ties in
first-stage order, then supplied the entire ranking to `pytrec-eval-terrier`.
We converted relevance labels to gains using `2**grade - 1` and encoded order
with unique scores. The [check](crosscheck.json) covers **24,468** query–policy
nDCG@10 values, 7,626 from the [source ledger](paired.csv) and 16,842 here.
This verifies the metrics given the recorded depths. Separate planner tests
check the decisions. A repeated policy evaluation is not another query.

## Reproduce

First follow [the calibration study](study.md#reproduce) to populate
`runs/study`. Place the original [ArguAna](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/arguana.zip)
and [SCIDOCS](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scidocs.zip)
archives in `data/` following the [BEIR dataset terms](https://github.com/beir-cellar/beir/wiki/Datasets-available).
The script checks both archive digests and the [MiniLM checkpoint](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a).
Retain the original filenames. Use the same Python environment and model
settings as the main study. No raw queries or passages are distributed here.

```sh
python scripts/prepare_transfer.py arguana --archives data --out runs/heldout --model data/minilm
python scripts/prepare_transfer.py scidocs --archives data --out runs/heldout --model data/minilm
python scripts/transfer.py --sources runs/study --targets runs/heldout --out runs/results
python -m pip install pytrec-eval-terrier==0.5.11
python scripts/crosscheck.py --sources runs/study --targets runs/heldout --ledgers runs/results --output runs/results/crosscheck.json
```

The third command only replays saved scores. The last command needs both
`paired.csv` from the original study and `transfer.csv` from this one in
`runs/results/`. To verify a model run against the bundled ledgers, omit
`--ledgers`. Hardware or tokenizer changes can alter individual model scores.

## 中文说明

先用 SciFact、NFCorpus 和 FiQA 的 1,591 条可用校准样本训练一个分配器，
再冻结模型，在 ArguAna 和 SCIDOCS 共 2,406 条新问题上测试。每批 30 条，
平均每题至多打分 3 次，最后一批按实际数量分配。我们在查看结果前写下
[对照设计](transfer-protocol.md)，并保留所有不利结果。

ArguAna 上，模型相对分差优先策略的 nDCG@10 提高 0.0092，
校正后的区间为 [0.0013, 0.0183]。与固定前三的差异仍无法确定。
SCIDOCS 上的两个区间都跨零，分差优先的点估计略高。两个数据集上，完整重排都取得了更高的实测分数，代价是打分次数超过三倍。

分配器在一批中给某个问题增加预算，可能让另一个问题失去机会。因此，这次
按整批而非单条查询重采样，并对四次主要比较调整区间。30 次重新分批只用来
观察分组敏感性。表中的 Hindsight 会读取测试标签，只用于估计给定动作集合
还有多少提升空间。按现有数据部署时，建议先在本领域回放对照实验。
