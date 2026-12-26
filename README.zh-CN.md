# RankLens Lab

**给 RAG 重排设定计算预算，并查清每一次排名变化。** 输入首轮检索结果，系统决定哪些问题可以跳过、哪些值得多看几篇。用自己的标注核对收益，找出平均分掩盖的退步。

[**查看 50 项策略对照**](https://huang-yuchi.github.io/ranklens-lab/comparison.html?lang=zh) · [实验总览](https://huang-yuchi.github.io/ranklens-lab/results.html?lang=zh) · [打开自己的报告](https://huang-yuchi.github.io/ranklens-lab/viewer.html?lang=zh) · [预算实验室](https://huang-yuchi.github.io/ranklens-lab/lab.html?lang=zh) · [快速安装](#快速安装) · [English](README.md)

[![PyPI](https://img.shields.io/pypi/v/ranklens-lab.svg)](https://pypi.org/project/ranklens-lab/) [![CI](https://github.com/Huang-Yuchi/ranklens-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Huang-Yuchi/ranklens-lab/actions/workflows/ci.yml)

**[0.5.0 发布说明](https://github.com/Huang-Yuchi/ranklens-lab/releases/tag/v0.5.0)** · [下载免安装离线版](https://github.com/Huang-Yuchi/ranklens-lab/releases/download/v0.5.0/RankLens-Lab-0.5.0-offline.zip)，解压后打开 `RankLens-Lab/START.html`。基础功能只需 Python 3.10+，无需 API Key。

## 预算完全一样时，什么因素改变了排名？

在 ArguAna 上，三种方案都打分 **4,210 次**。按照首轮分差分配时，nDCG@10 为 0.42690。
只允许跳过或重排十篇时，岭回归得分为 0.42654。允许它再选择重排两篇或五篇后，得分升至
0.43614。同样的改动在 SCIDOCS 上略有下降。50 项探索性比较经过 Holm 校正后，均未达到 0.05 的显著性阈值。

[![逐批查看五个数据集的打分分配、效果差异与配对置信区间](docs/comparison-zh.png)](https://huang-yuchi.github.io/ranklens-lab/comparison.html?lang=zh&dataset=arguana&control=ridge_flex-ridge_ten)

- **[查看逐题决策](https://huang-yuchi.github.io/ranklens-lab/comparison.html?lang=zh&dataset=arguana&control=ridge_flex-ridge_ten)**。在 124 个批次、3,677 条测试查询上切换对照组，核对[匿名逐题记录](docs/controlled.csv)和[复现方法](docs/controlled.md)。
- **[训练 MLP 收益预测器](docs/mlp.md)**。运行 `python -m pip install "ranklens-lab[router]"`，训练时选择 `fit-router --predictor mlp`。保存模型后，预算规划无需 PyTorch。五个数据集上，MLP 的五次训练均值都略低于岭回归，因此默认保留岭回归。
- **[对照论文方法](docs/cutoff.md)**。查看 Greedy-k 和 Choppy Transformer 适配版本在有无共享预算限制时的表现。
- **[查看 LabPilot 实测](docs/labpilot.md)**。本机 Qwen3 共生成 63 条回答。21 个问题按需打分 10 次，全量线性重排打分 210 次。原始向量检索和按需方案都首位命中 17 次。助手和私人问答记录保留在本地。

## 计算成本和排序质量

| 实际问题 | 测量结果 | 怎么验证 |
| --- | --- | --- |
| 有 900 次打分机会，必须给 300 个问题各分三次吗？ | SciFact 上按需重排的 nDCG@10 为 **0.6834**，固定前三为 **0.6642**。两种方法均新增 22 条首位命中，相对 BM25 分别丢失 8 条和 20 条。 | [比较六种策略](https://huang-yuchi.github.io/ranklens-lab/lab.html?lang=zh) |
| 批量变大，精确动态规划太慢怎么办？ | 在三个测试集的 **1,271 条查询**上，快速规划器与精确解的每个深度选择都一致。FiQA 规划中位耗时 **233.84 → 6.96 毫秒**，未计模型推理。 | [误差上界与五次计时](docs/scaling.md) |
| 相同的打分次数意味着相同的开销吗？ | NFCorpus 的两种方案同样打分 848 次，用量相差 3,041 个 token。给定 204,818 的上限，按 token 规划用了 **204,807**。 | [实际分词结果](docs/tokens.md) |

[![RankLens 实验总览，查看质量、规划时间、token 开销与跨领域表现](docs/results-zh.png)](https://huang-yuchi.github.io/ranklens-lab/results.html?lang=zh)

## 按场景选择入口

- **正在迭代检索系统**　把 `compare` 生成的 `report.json` 拖入[报告查看器](https://huang-yuchi.github.io/ranklens-lab/viewer.html?lang=zh)，切换 K 值，查看每条查询的排名变化，再导出复核清单。整个过程在本机完成。
- **已有 RAG 服务**　用 [AsyncRouter](docs/streaming.md) 收集并发请求，让它们共享预算。可设置队列上限、等待时间、调用超时以及模型失败时是否返回原排名。
- **需要离线处理大量请求**　先用 [fit-router](docs/routing.md) 从独立的校准数据估计重排收益，再用 `route --solver bounded` 计算计划。10 万条合成查询的规划中位耗时为 1.51 秒，计时不含检索与推理。
- **需要验证换领域后的效果**　在 3 个数据集校准后，冻结同一分配器，在 ArguAna 和 SCIDOCS 的 2,406 条独立查询上进行[跨领域实验](docs/transfer.md)。查看逐批对照和 30 种分批顺序下的波动。

**分配器换到新领域后仍然可靠吗？** 以首轮前两名分差最小的问题优先重排作为对照，ArguAna 上的主实验提升了 0.0092 nDCG@10，调整后的区间为 [0.0013, 0.0183]。SCIDOCS 上分差规则略高，区间跨零。对同一批问题重新分组 30 次，路由器分别在 30 次和 1 次中领先。实际部署前应在本领域回放。五个数据集共 3,677 条测试查询、24,468 条策略记录，已用独立的 TREC 评测库[逐条核对 nDCG](docs/crosscheck.json)。

## 在各自领域内校准有多大收益？

我们固定 MS MARCO MiniLM-L6 的参数，在每个数据集上用独立的校准数据训练分配器。三个 BEIR 官方测试集共 **1,271 条查询**，主实验把预算上限设为平均每条查询打分 3 次。

| nDCG@10 | BM25 | 固定前三 | 按需分配 | 全部重排 | 按需减固定，配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | --- |
| [SciFact](https://huang-yuchi.github.io/ranklens-lab/lab.html?lang=zh&dataset=scifact&budget=3) | 0.6617 | 0.6642 | **0.6834** | 0.6705 | +0.0193 [+0.0044, +0.0355] |
| [NFCorpus](https://huang-yuchi.github.io/ranklens-lab/lab.html?lang=zh&dataset=nfcorpus&budget=3) | 0.3081 | 0.3137 | 0.3168 | **0.3234** | +0.0031 [−0.0023, +0.0084] |
| [FiQA](https://huang-yuchi.github.io/ranklens-lab/lab.html?lang=zh&dataset=fiqa&budget=3) | 0.2360 | 0.2471 | 0.2503 | **0.2728** | +0.0032 [−0.0032, +0.0102] |

全部重排需要打分 12,086 次，按需分配用了 **3,813 次，减少 68.45%**。减少打分有代价，FiQA 和 NFCorpus 的全部重排分数更高。在同一预算上限下，只有 SciFact 相对固定前三的提升区间完全高于零。与按首轮分差排序的简单规则相比，三个数据集都没有足够证据断言谁更好。[实验设置和实测耗时](docs/study.md) · [逐题数据 CSV](docs/paired.csv)

## 接入自己的检索系统

- **[按收益分配预算](docs/routing.md#中文快速上手)**　用岭回归估计重排前 2、5、10 篇各能带来多少收益，再用多选背包动态规划分配打分次数。规划时只看问题和首轮结果，可以先用 `--plan-only` 检查方案。
- **[拦截分组退步](docs/audit.md)**　按语言、业务线等维度交叉检查。用配对区间评估 nDCG 变化，用精确 McNemar 检验与 Holm 校正检查首位命中率是否下降，可接入 GitHub Actions。
- **[逐题盲审](https://huang-yuchi.github.io/ranklens-lab/?lang=zh)**　对比两份检索结果，隐藏来源后评审候选段落，把复核过的判断转换成训练样本。在线盲审使用 9 条自编示例。
- **[导入已有排名](docs/integrations.md#中文快速上手)**　支持 LangChain 和 LlamaIndex 原生对象，或保存到本地的 Dify、RAGFlow 响应。基础功能只依赖 Python 标准库，不需要 API Key。

## 快速安装

建议在 Python 3.10 或更高版本的虚拟环境中安装。包名和命令名都是 `ranklens-lab`，Python 中使用 `import ranklens_lab`。名称相似的 `ranklens` 属于另一个项目。

### 从 [PyPI](https://pypi.org/project/ranklens-lab/) 安装

```sh
python -m pip install --upgrade ranklens-lab
ranklens-lab --version
ranklens-lab demo --out runs/demo
ranklens-lab viewer --output runs/viewer.html
```

打开 `runs/viewer.html`，拖入生成的 `runs/demo/report.json`。选择“丢失命中”，把截断位置 K 从 1 改成 2，两条退步中有一条会恢复命中。查看器命令只写入新文件，已有查看器可直接打开。

![同一条查询在两个版本中的排名变化](docs/viewer-zh.png)

已经有分开的校准集和测试集？按[实验协议](docs/study.md#reproduce)准备首轮排名和完整重排分数后，运行 `python examples/pilot.py --dataset runs/study/scifact --out runs/pilot`。程序用固定前三实际花费的打分次数设置上限，生成可拖入查看器的 `report.json` 和可检查的 `budget.json`。目录中包含原始查询，请仅在本机使用。

双击 **`runs/demo/index.html`** 即可离线查看报告。9 道手写的中英文问题中，有 **4 条新增首位命中、2 条丢失首位命中**。可在 `runs/demo/summary.md` 核对。如果终端找不到命令，使用 `python -m ranklens_lab demo --out runs/demo`。

### 从源码安装

如果要修改代码，下载或克隆仓库后，在包含 `pyproject.toml` 的目录中运行 `python -m pip install .`。[工作流示例](examples/workflow.py) 也从这个目录运行。

### 体验演示

如果默认显示英文，点击右上角的“中文”。

1. **找到退步的问题。** 在“命中变化”处选中丢失命中的类别。学习率问题的新首位段落也可能回答问题，只是没有标注。清缓存的问题则排到了会删除权重的文档，违反了用户要求。
2. **核对证据。** 打开“盲审”，在看不到原始名次和标签的情况下给候选打 0 到 3 分。拿不准可以跳过，离开页面前记得导出。给另一位评审时可以在地址末尾加上 `?lang=zh#review`。
3. **重新评测。** 复核意见存为新的标签版本，用同一份新标签同时重算两套结果。工具会保留原评分，避免悄悄改分。

如果想跳过手动打分，下面的命令会用一条示例复核记录，把学习率问题的新首位文档补标为 2 分。先执行上一步的 demo。

```sh
ranklens-lab review --queries runs/demo/inputs/queries.jsonl --corpus runs/demo/inputs/corpus.jsonl --reviews runs/demo/inputs/reviews.jsonl --output runs/revised.jsonl
ranklens-lab compare --queries runs/revised.jsonl --corpus runs/demo/inputs/corpus.jsonl --baseline runs/demo/inputs/baseline.jsonl --candidate runs/demo/inputs/candidate.jsonl -k 1 --out runs/revised
```

打开 `runs/revised/index.html`。退步数从 2 条变为 1 条。两次检索结果完全一样，变化来自标注。这也解释了为什么不应把所有未标注文档直接当成负样本。

[为什么给 RAG 加了 Reranker，效果反而变差了？](https://huang-yuchi.github.io/ranklens-lab/reranking.html) 这篇文章回顾了较早的 BERT 实验，解释 33 条改善与 30 条退步如何被平均值掩盖。

## 接入自己的 RAG

把现有检索日志导出为 UTF-8 JSONL。每行一个对象，所有 ID 使用字符串。

| 文件 | 一行示例 | 用途 |
| --- | --- | --- |
| `queries.jsonl` | `{"id":"q1","query":"如何清缓存并保留权重","qrels":{"keep":3,"wipe":0}}` | 问题和人工标注 |
| `old.jsonl` | `{"id":"q1","ranking":["wipe","keep"]}` | 原方案结果 |
| `new.jsonl` | `{"id":"q1","ranking":["keep","wipe"]}` | 新方案结果 |
| `corpus.jsonl` | `{"id":"keep","text":"只删除临时缓存文件。"}` | 每篇文档一行，还需补齐 wipe |

```sh
ranklens-lab compare --queries queries.jsonl --baseline old.jsonl --candidate new.jsonl --corpus corpus.jsonl -k 1 --out runs/audit
```

没有文档正文时可省略 `--corpus`，报告只显示 ID。每个查询都要有结果记录，未召回时用空列表。0 表示明确无关，1 至 3 表示相关程度，没标过的文档不写。确认无答案可用空对象 `{}`，没有评审过的问题不要冒充无答案问题。

报告中可以查看命中率、召回率、精确率、MRR、nDCG、配对置信区间和逐条变化。如果原日志有 `latency_ms`，还能比较 P50 和 P95。报告包含原文，**请勿把含私有资料的报告上传至公共仓库**。

## 继续训练和优化

在源码仓库根目录运行 `python examples/route.py`，可以先试一次只有两次打分机会的预算分配。运行 `python examples/audit.py`，可以看到关键分组退步时如何拦截上线。运行 `python examples/workflow.py`，可以在 CPU 上走完训练集挖掘、模型训练、保存、重载、独立问题重排和结果对比。这个小例子用于验证接口。

- [检索与融合](docs/retrieval.md) 支持 BM25、TF-IDF、预计算向量、RRF 和混合召回。需要本地向量模型时安装 `python -m pip install "ranklens-lab[dense]"`。
- [困难负样本与复核](docs/format.md) 默认只把明确标为 0 的结果当作训练负例。未标注的结果进入复核队列。请分开训练集、调参集和最终评测集。
- [模型训练](docs/training.md) 提供轻量线性排序模型、可选的 Transformer 交叉编码器和教师蒸馏。安装扩展使用 `python -m pip install "ranklens-lab[neural]"`。传入远程模型 ID 可能下载文件。
- [计算预算实验](docs/benchmark.md) 包含 SciFact 公开数据集上的结果，解释什么时候可以跳过重排，以及怎样复现。
- [切片对比](docs/evidence.md) 用原文位置保留证据，支持同一字符预算下的覆盖率比较。
- [TREC 导入](docs/trec.md) 和 [minBERT、LabPilot 导入](docs/import.md) 可以直接转已有排名，无需重新训练。
- [CI 检查](docs/format.md) 支持设置允许退步的查询数、nDCG 变化下限和 P95 延迟上限。

工具评估的是检索阶段。正确证据不在保存的候选列表，只能说明该列表没有召回它。最终生成答案是否正确还需额外评测。参考检索器把语料载入内存，大型知识库建议导入已有搜索服务的结果。

项目代码和原创示例采用 [MIT 许可证](LICENSE)。外部数据与模型按原作者条款使用。

[参与开发](CONTRIBUTING.md) · [下载发行版](https://github.com/Huang-Yuchi/ranklens-lab/releases)
