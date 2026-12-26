# Predict the gain of a second pass with a small neural network

[中文快速上手](#中文快速上手) · [Controlled experiments](controlled.md) · [Baseline and features](routing.md#what-the-router-learns) · [Input files](format.md)

Should a small gap between the top two scores trigger an expensive second pass?
That decision can depend on the rest of the list. A multilayer perceptron
(MLP) can learn such interactions. It shares one hidden layer across all
candidate depths. The default network has **179 trainable scalars** across
seven inputs, 16 hidden units and three outputs.

The MLP changes only the gain predictor. Keep the retriever, candidate lists,
frozen scorer, feature normalization, allowed depths, query batches and budget
identical when comparing it with ridge regression. The default predictor
remains ridge. An extra layer can overfit a small calibration set.

## Fit with PyTorch, serve with Python

Install `python -m pip install "ranklens-lab[router]>=0.5.0"` from PyPI, or
`python -m pip install ".[router]"` in a source checkout. The MLP uses CPU PyTorch. It needs
no network access, GPU or downloaded model once the paired calibration files
are ready. See [calibration steps](routing.md#train-plan-and-run) for preparing
the three files. Keep queries with no retrieved positives if they have
positive judgments elsewhere in the corpus.

```sh
ranklens-lab fit-router --predictor mlp --queries dev/queries.jsonl --baseline dev/bm25.jsonl --scored dev/full.jsonl --depths 2 5 10 -k 10 --seed 42 --hidden 16 --epochs 120 --lr 0.01 --l2 0.001 --output mlp.json
ranklens-lab route --router mlp.json --queries test/queries.jsonl --baseline test/bm25.jsonl --budget 600 --plan-only --output plan.jsonl
```

The second command reads only the saved model, query text and first-stage
results. It works on a standard installation without Torch or NumPy. The
[bounded solver](scaling.md), [token budgets](tokens.md) and [async router](streaming.md)
accept the same predictions or model. A neural document scorer has its own
runtime requirements.

## Python example

Two calibration rows show opposite effects of reranking. This example
checks the interface and the budget. Evaluate quality on independent data.

```python
import json

from ranklens_lab.mlp import fit_mlp
from ranklens_lab.routing import plan

queries = [
    {"id": "c1", "query": "payment", "qrels": {"B": 1}},
    {"id": "c2", "query": "terms of service", "qrels": {"A": 1}},
]
baseline = [
    {"id": "c1", "ranking": ["A", "B"], "scores": [1, 1]},
    {"id": "c2", "ranking": ["A", "B"], "scores": [9, 4]},
]
full = [dict(id=q["id"], ranking=["B", "A"], scores=[3, 1]) for q in queries]
model = fit_mlp(queries, baseline, full, depths=[2], k=1, seed=42)
portable = json.loads(json.dumps(model, allow_nan=False))

batch = {"q1": "invoices", "q2": "change my account"}
first = [dict(baseline[0], id="q1"), dict(baseline[1], id="q2")]
assert plan(portable, batch, first, budget=2) == {"q1": 2, "q2": 0}
```

## Training and evaluation

For each calibration query, compute the change in graded nDCG@k from
reranking each prefix. The model receives the same standardized first-stage
features as the [ridge router](routing.md#what-the-router-learns). A free
skip always has gain zero. Only positive depths get prediction heads.

For an input row x, predict `W2 tanh(W1 x + b1) + b2`. The loss is the mean
over queries of the **sum** of squared errors across actions, plus
`l2 × (sum(W1²) + sum(W2²))`. Both biases are unpenalized. This normalization
differs from ridge's sum over all observations, so its `alpha` has a different
scale. The output starts at the calibration mean for each depth. Full-batch
Adam updates all layers for a fixed number of epochs. The resulting JSON
stores the training settings and final mean squared-error sum per query in
`training.mean_query_sse`. This is an in-sample diagnostic.

- The shared preprocessing sorts calibration rows by ID, filters unroutable
  rows and blocks reused IDs or normalized query text, including skipped rows.
  Treat calibration fingerprints in the JSON file as sensitive metadata.
- A local CPU generator initializes the hidden weights. Set `OMP_NUM_THREADS=1`
  and `MKL_NUM_THREADS=1` before running a repeatable CPU benchmark. Exact
  results can differ across PyTorch versions and machines.
- At prediction time the router clips standardized inputs to ±5 and gains
  to [−1, 1]. The exact planner optimizes **predicted** total gain. Measure
  realized quality and actual pair counts separately.
- Choose model settings before final evaluation. Compare seeds on the same
  held-out batches. Report variation across fits separately from uncertainty
  across batches, since repeated fits reuse the same evaluation queries.

## 中文快速上手

运行 `python -m pip install "ranklens-lab[router]>=0.5.0"` 安装训练依赖。
上面的命令用校准集训练一个小型神经网络。它读取问题长度和首轮检索分数等七个特征，
同时预测重排前 2、5、10 篇文档对 nDCG@10 的影响。随后，预算规划器决定每个问题要
重排几篇，也可以跳过。默认网络有 179 个可训练参数。训练使用 CPU，规划时只需要基础包
和导出的 JSON 文件。实际执行神经网络重排时，仍需准备文档打分模型。

比较岭回归和 MLP 时，请固定候选文档、打分模型、可选深度、分批方式和预算。用独立的
校准集训练，在相同测试批次上核对 nDCG、实际打分次数和首位退步样本。训练误差降低
不能保证换一个领域后排序更准。若只有少量校准样本，建议保留岭回归作为对照。
