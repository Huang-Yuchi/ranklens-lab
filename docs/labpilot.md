# LabPilot · does reranking change the answer?

[中文结论](#中文结论) · [Aggregate measures](labpilot-metrics.json) · [Budget routing](routing.md)

This is a local trial of a **machine-learning experiment diagnosis assistant**.
The application retrieves Chinese notes, routes optional reranking through RankLens
and asks a local Qwen3 model to answer with evidence IDs. The assistant lives in a
separate private application. Its chat history, original text, checkpoints and
index are excluded from this package. The default assistant still runs without
RankLens.

## From question to answer

1. The assistant's `search_knowledge` tool queries BGE-M3 and FAISS. The
   reranking path takes ten candidates from 14 chunks in ten notes.
2. A ridge model estimates the change in nDCG@3 from rescoring 2, 3, 5 or 10
   chunks. In single-request mode the cap is five, so ten cannot be selected.
   Score only the planned prefix, preserving the original dense score, rank,
   chunk ID and source. For a group of requests the bridge can share a cap.
3. A local pairwise linear ranker orders that prefix. The frozen model differs
   from the English MiniLM used in the [BEIR study](controlled.md).
   Invalid model input or stale index metadata can trigger a visible fallback.
4. The three highest-ranked chunks go to Qwen3-4B-Instruct-2507 Q4_K_M.
   A second trial lets the agent choose the tool, retrieval query and depth of
   evidence returned to the answer model through the application's normal API.

## Retrieval and generation

We deduplicated the existing function-calling data by normalized tool-query text.
54 training queries supplied 162 weakly labeled pairs. For each retrieved
reference, combine its best-ranked chunk with the first three chunks from other
documents. Other notes may also be relevant. An independent set of 11 queries
supplied the 110 scores for calibrating the ridge router. Chunks from a reference
document inherit the document label. This can overstate passage-level relevance.
No test queries entered training. All splits share the small knowledge base.

The 21 test requests use the annotated search arguments, bypassing tool choice.
We reran retrieval and generation for each policy in randomized order, using
temperature zero and seed 42. All 63 responses came from the local model.

| Policy | Pairs scored | Hit@1 | Hit@3 | Reference cited | Valid citation IDs | Median wall time | Mean AI score / 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense retrieval alone | 0 | 17 | 18 | 18 | 21 | 2.63 s | 1.52 |
| Adaptive RankLens | 10 | 17 | 18 | 18 | 21 | 2.94 s | 1.55 |
| Rerank all ten | 210 | 11 | 16 | 14 | 19 | 2.98 s | 1.45 |

Adaptive routing selected four queries, changing the ordered top three on two.
In this run it saved 200 pair evaluations relative to always reranking.
**Dense retrieval alone preserved the same aggregate hit counts and required
no extra scoring.** This trial does not establish better answers or lower
latency than dense retrieval. Timings include generation, local server load
and cold starts. Requests ran sequentially on shared hardware. The scorer
is inexpensive and a pair count is not a GPU or monetary cost.

A valid citation count requires at least one recognized ID, all present in the
prompt. The reference measure counts answers citing at least one supplied chunk
from the target note. Neither measure verifies support for every claim.

For an exploratory content check we stripped citation IDs, deduplicated
identical question/answer pairs and shuffled them. Two separate runs of the same
AI model family scored 56 items without policy labels. Scores of 0, 1 and 2
denote a failed, partial and useful correct answer respectively. The two runs
agreed on 45 items. Identical text receives identical scores across arms.
They saw no source texts or experiment logs. These are correlated model
judgments, not human grades. Small differences should not be used to rank
the systems.

## Agent tool decisions

We also submitted the 20 standalone user prompts to the actual FastAPI
`/diagnose` route in process, once per arm in randomized order. We excluded
one follow-up that needs previous conversation history. Ollama ran real tool
decisions and generation. Both arms returned HTTP 200 and completed every
turn. Each made 30 chat-model requests across those 20 prompts.

| Stage | Original | Adaptive |
|---|---:|---:|
| Successful knowledge search | 10 | 10 |
| Target note retrieved | 7 | 8 |
| Successful trace with valid citations including the target | 7 | 8 |
| Additional pair scores | 0 | 2 |

The structural check requires a completed answer, successful tool calls,
a retrieved reference, a citation to that reference and no recognized citation
outside the supplied evidence. It does not grade semantic correctness.

**The extra pass was unrelated to rescoring.** For a question about near
duplicates across splits the model generated different search strings. The
adaptive arm scored zero pairs on that question. None of its ten searches
changed the candidate order. Two searches had different tool arguments,
despite the same configured seed. Ten prompts per arm never reached retrieval.
Improving when the agent seeks evidence is a separate, higher-priority problem
in this example.

## 中文结论

此次接入使用本机的机器学习实验诊断助手。先比较给定检索词的 21 组回答，再让
Agent 在原始单轮问题上自行调用工具。两轮实验的问题存在重合，不能合并为独立样本。

按需方案只为 4 个问题打了 10 次分，2 个问题的前三条证据顺序发生变化。对比每题都
重排十篇的方案，节省了 200 次线性打分。原始向量检索与按需重排都首位命中 17 次，
引用目标笔记 18 次。原始检索的耗时中位数更短。建议保留默认检索作为对照，先扩充
知识库和真实标注，再决定是否长期启用。评分由同一模型家族的两次独立盲评给出，
只作为排查参考。

20 个单轮问题中，两组各有 10 题调用知识检索。满足工具调用和引用条件的回答分别有
7 条和 8 条。新增通过的问题使用了不同检索词，按需方案实际打分为零。无法把这次
变化归因于重排。这些是结构化检查结果，不代表回答正确率。

本地配置、启动器和复现实验脚本在助手项目里。这里仅收录聚合指标，避免把用户的
提问和知识库打包进通用工具。
