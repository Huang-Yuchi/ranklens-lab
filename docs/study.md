# Which queries deserve a second pass?

[Interactive budget lab](https://huang-yuchi.github.io/ranklens-lab/lab.html) ·
[Per-query CSV](paired.csv) · [Router specification](routing.md) · [中文说明](#中文说明)

A queue of 300 queries arrives with ten candidate passages per query.
You can score at most 900 pairs. Should you score three for everyone, or
rerank ten for some queries and leave other rankings untouched?

We fixed **three pairs per query on average** as the main comparison before
scoring the test splits. The explorer also shows all integer caps from 0 to
10. Picking the best point on those test curves would require new evaluation
data to support a deployment claim.

## Results

Across **1,271 test queries**, the router selected **3,813 of 12,086**
possible scores (68.45% fewer than full reranking). This count excludes
offline calibration. The three calibration runs together cost 15,697 scores.
Use the per-collection comparisons below to judge the quality cost.

| nDCG@10 | BM25 | Full | Fixed 3 | Random | Small gap first | Learned | Learned − fixed, paired 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SciFact | .6617 | .6705 | .6642 | .6628 | .6774 | **.6834** | +.0193 [+.0044, +.0355] |
| NFCorpus | .3081 | **.3234** | .3137 | .3129 | .3143 | .3168 | +.0031 [−.0023, +.0084] |
| FiQA | .2360 | **.2728** | .2471 | .2478 | .2462 | .2503 | +.0032 [−.0032, +.0102] |

| Test pairs | Full | Fixed 3 | Random | Gap | Learned | Learned Hit@1 gains / losses vs BM25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact | 3,000 | 900 | 900 | 900 | 900 | 22 / 8 |
| NFCorpus | 2,606 | 848 | 969 | 969 | 969 | 23 / 7 |
| FiQA | 6,480 | 1,944 | 1,940 | 1,940 | 1,944 | 43 / 22 |

**SciFact is the clearest case for allocating depth.** With exactly 900
scores, the router skipped 187 queries, reranked five documents for 46
and ten for 67. Compared with fixed top three, the same 22 first-place
gains came with 8 losses instead of 20, relative to BM25. The two policies
need not have gained the same individual queries. The interval for the
difference from small-gap-first still includes zero [−.00008, +.01357].

**When coverage matters, spending more can help.** On FiQA, full reranking
beats routing by .0225 nDCG. On NFCorpus, even a perfect allocation cannot
help the 25 test queries with no first-stage matches. Improve retrieval
before increasing reranking depth for those queries. None of the three
collections establishes a clear win over the simple gap rule at this cap.

## How to read the comparison

Each query starts from the same BM25 top ten. Every policy uses the same
frozen [MS MARCO MiniLM-L6-v2 checkpoint](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a).
Only the chosen prefix can change order. Ties preserve BM25 order. No
policy can bring a missing passage into the pool.

| Policy | Decision made before seeing test cross-encoder scores |
| --- | --- |
| BM25 | Keep all first-stage rankings |
| Full | Score all available candidates when there are at least two |
| Fixed | Give each query the integer cap, clipped to the available pool. At 0 or 1, skip |
| Random | Visit queries in SHA-256 order of `42:<query ID>`. Score a full pool if it fits. One reproducible draw |
| Gap | Like Random, in ascending BM25 top-two score gap order, breaking ties by query ID |
| Learned | Predict the nDCG change for prefixes of 2, 5 or 10. Solve a multiple-choice knapsack with a free skip action |

All budgeted methods share an **upper bound** on pairs. Short pools and
nonpositive predictions can leave capacity unused. The solver maximizes
predicted utility, with no guarantee on realized quality. In particular, a
small first-stage gap may mean that passage rankings are ambiguous or that
all options are bad. The planner sees a batch up front. Use bounded batches
for a queue. This experiment does not measure a streaming service.

### Splits and leakage controls

| BEIR archive | Documents | Calibration source | Dropped overlaps | Used for ridge fit | Official test |
| --- | ---: | --- | ---: | ---: | ---: |
| NFCorpus | 3,633 | 324 dev | 1 | 284 | 323 |
| SciFact | 5,183 | 809 train | 2 | 807 | 300 |
| FiQA | 57,638 | 500 dev | 0 | 500 | 648 |

- Fit **one router per collection**. Remove calibration queries with overlapping
  IDs or matching test text after NFKC, case folding and whitespace
  normalization. No test labels enter fitting. The previous [BERT study](benchmark.md)
  already explored SciFact's test split. These results do not establish
  generalization of one fitted router to an unseen domain.
- Keep queries with no retrieved positives. Calibration needs a positive
  judgment and at least two candidates. NFCorpus has 39 remaining calibration
  rows too short to rerank and 35 such test rows, including 25 empty results.
  All 323 test rows count in the mean. FiQA has 38 blank documents. A
  punctuation-only placeholder preserves the IDs and judgments without
  contributing a searchable token.
- Use the built-in BM25 index (title, newline, body), case-folded word tokens,
  no stemming, no stop list, k1 = 1.2, b = 0.75. Keep up to ten matching
  documents. Score raw logits in evaluation mode, with a 256-token limit for
  each pair. The seven predictors, standardization, ridge penalty of 20,
  action set and objective are shared by all collections.
- Compute nDCG@10 using gain `2^grade − 1` and log base 2 discount. This
  matters for graded NFCorpus labels, so compare within this protocol.
  MRR@10 and Hit@1 treat any positive grade as relevant. Unjudged documents
  score zero, which can penalize useful but unlabeled passages.
- The paired 95% percentile intervals use 2,000 draws with replacement on
  query-level differences (seed 42), conditional on the fitted models and
  the realized plans. They do not include retraining, allocation on new
  queues, repeated random orders or correction across the interactive
  sweep. An interval spanning zero cannot establish equivalence.

### What actually ran

Full scores are computed once. The chart replays independent scores, and the
CSV records the main comparison without query text, passage text or original
IDs. The row number aligns policies within a dataset. The reference CSV has
six rows per query. [Tests](../tests/test_study.py) independently reconstruct
the primary values, counts, depth distributions and paired differences.

The table reports **median seconds for the entire test batch**. It includes
planning, grouping pairs by approximate length, tokenization, forward passes,
transfers, sorting and CUDA synchronization. It excludes disk I/O, model
loading, retrieval, fitting and the prior score-cache run.

| Collection | Full | Fixed 3 | Learned | Planner alone, median ms |
| --- | ---: | ---: | ---: | ---: |
| SciFact | 7.80 | 2.16 | 2.38 | 35.8 |
| NFCorpus | 6.41 | 2.12 | 2.46 | 64.8 |
| FiQA | 14.05 | 4.68 | 4.42 | 432.8 |

We ran each policy three times per dataset, rotating order after warming up
with 30 pairs. All 27 runs used packed batches of up to 10 pairs. Every
returned ranking matched replay. The [raw timings](timing.json) show
substantial variation on this shared laptop, including one 23.34-second
SciFact full pass. Do not extrapolate these measurements to per-request
latency or a production service. Score counts are more reproducible.

Environment: Windows, NVIDIA GeForce RTX 4060 Laptop GPU, Python 3.13.18,
PyTorch 2.12.0+cu132 and Transformers 4.57.6 for inference. The budget
curves used the Python 3.12 standard library. Exact planning time grows
with both queue size and budget. On FiQA the planner alone accounted for
about a tenth of total routed time using the medians.

## Reproduce

From a checkout, use Python 3.10+ and a virtual environment. The following
commands use the optional neural extra. For a GPU, install the appropriate
PyTorch build first. Place these original [BEIR archives](https://github.com/beir-cellar/beir/wiki/Datasets-available)
under `data/` according to their dataset terms. The repository does not
redistribute them.

- [NFCorpus](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip)
- [SciFact](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip)
- [FiQA](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip)

```sh
python -m pip install ".[neural]"
hf download cross-encoder/ms-marco-MiniLM-L6-v2 config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt --revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --local-dir data/minilm
python scripts/prepare_study.py nfcorpus --archives data --model data/minilm --out runs/study
python scripts/prepare_study.py scifact --archives data --model data/minilm --out runs/study
python scripts/prepare_study.py fiqa --archives data --model data/minilm --out runs/study
python scripts/study.py --runs runs/study --out runs/results
python scripts/time_study.py --runs runs/study --model data/minilm --batch-size 10 --output runs/results/timing.json
python examples/audit.py --study-root runs/study
```

The preparation script checks the archive and weight digests, reads only
the expected members and writes local JSONL files. Use fresh run directories.
Rankings can differ slightly with hardware or numerical kernels. To view a
new run offline, copy `lab.html`, `lab.css` and `lab.js` from `docs` alongside
the generated `lab-data.js` and `paired.csv`. Open that copy of `lab.html`.
Never distribute runs containing the original documents or private queries.

## 中文说明

每个数据集都保留官方测试集，单独训练一个预算分配器。它先看查询长度和首轮检索分数，
估计重排前 2、5、10 篇文档各能带来多少收益，再用动态规划决定哪些问题跳过、哪些多算几篇。
三个数据集共 1,271 个测试问题，主实验允许平均每个问题最多计算 3 对。先比较相同上限下的
固定深度和分差规则，再与不限预算的完整重排比较。评分对数衡量模型工作量，实际用时见上表。

[打开中文实验室](https://huang-yuchi.github.io/ranklens-lab/lab.html?lang=zh) 后，切换数据集和预算。
曲线里的点都来自已保存的模型分数。主实验的逐题结果可从 [CSV](paired.csv) 下载。
置信区间跨过零时，当前样本不足以确定提升方向。上线前应在自己的校准集上重新拟合，
用独立数据验证，再检查[各业务分组的退步情况](audit.md)。
