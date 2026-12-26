# RankLens Lab

[![PyPI](https://img.shields.io/pypi/v/ranklens-lab.svg)](https://pypi.org/project/ranklens-lab/)

**换了检索模型，平均分涨了。原来答得对的哪些问题现在找不到证据了？**

**[直接打开中文演示](https://huang-yuchi.github.io/ranklens-lab/?lang=zh)** · [试试盲审](https://huang-yuchi.github.io/ranklens-lab/?lang=zh#review) · [English](README.md) · [真实实验](docs/benchmark.md) · [下载发行版](https://github.com/Huang-Yuchi/ranklens-lab/releases/latest) · [参与开发](CONTRIBUTING.md)

RankLens Lab 帮你对比两版检索结果，逐条查看排名变化，复核疑似漏标的文档，再把确认过的样本用于训练。适合做知识库问答、企业搜索、检索算法实验的开发者。基础功能只需要 Python 3.10 或更高版本，不用 API Key、显卡或数据库。

**[技术文章｜为什么给 RAG 加了 Reranker，效果反而变差了？](https://huang-yuchi.github.io/ranklens-lab/reranking.html)**　用实际的 300 条测试查询，追踪平均分背后的 33 条改善和 30 条退步，附分组图和复现代码。

**[接入 LangChain、LlamaIndex、Dify 和 RAGFlow](docs/integrations.md#中文快速上手)**　既能直接读取 Python 检索对象，也能在本地导入保存的响应文件。无需提交平台密钥。

![中文检索评测工作台，筛选退步问题并对比原始证据](docs/report-zh.png)

**免安装体验**　下载仓库 ZIP，解压后双击 [docs/index.html](docs/index.html)，即可查看示例并体验盲审。在 GitHub 文件页上直接点击会显示源代码。

## 快速安装

建议在 Python 3.10 或更高版本的虚拟环境中安装。包名和命令名都是 `ranklens-lab`，Python 中使用 `import ranklens_lab`。名称相似的 `ranklens` 属于另一个项目。

### 从 [PyPI](https://pypi.org/project/ranklens-lab/) 安装

```sh
python -m pip install ranklens-lab
ranklens-lab --version
ranklens-lab demo --out runs/demo
```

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

在源码仓库根目录运行 `python examples/workflow.py`，可以在 CPU 上走完训练集挖掘、模型训练、保存、重载、独立问题重排和结果对比。这个小例子用于验证接口。

- [检索与融合](docs/retrieval.md) 支持 BM25、TF-IDF、预计算向量、RRF 和混合召回。需要本地向量模型时安装 `python -m pip install "ranklens-lab[dense]"`。
- [困难负样本与复核](docs/format.md) 默认只把明确标为 0 的结果当作训练负例。未标注的结果进入复核队列。请分开训练集、调参集和最终评测集。
- [模型训练](docs/training.md) 提供轻量线性排序模型、可选的 Transformer 交叉编码器和教师蒸馏。安装扩展使用 `python -m pip install "ranklens-lab[neural]"`。传入远程模型 ID 可能下载文件。
- [计算预算实验](docs/benchmark.md) 包含 SciFact 公开数据集上的结果，解释什么时候可以跳过重排，以及怎样复现。
- [切片对比](docs/evidence.md) 用原文位置保留证据，支持同一字符预算下的覆盖率比较。
- [TREC 导入](docs/trec.md) 和 [minBERT、LabPilot 导入](docs/import.md) 可以直接转已有排名，无需重新训练。
- [CI 检查](docs/format.md) 支持设置允许退步的查询数、nDCG 变化下限和 P95 延迟上限。

工具评估的是检索阶段。正确证据不在保存的候选列表，只能说明该列表没有召回它。最终生成答案是否正确还需额外评测。参考检索器把语料载入内存，大型知识库建议导入已有搜索服务的结果。

项目代码和原创示例采用 [MIT 许可证](LICENSE)。外部数据与模型按原作者条款使用。
