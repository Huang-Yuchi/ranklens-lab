# Share a reranking budget across concurrent requests

[中文快速上手](#中文快速上手) · [Runnable example](../examples/streaming.py) · [Benchmark](#measure-a-burst-workload)

A help center has 16 searches waiting. At an average cap of three scores per
search, a single request in isolation cannot afford a five-document prefix.
A batch of 16 can spend up to 48 scores. It can keep some rankings untouched
and score five or ten candidates for others.

`AsyncRouter` runs inside an existing Python application. It accepts ranked
passages from the retriever, collects a short batch, allocates the shared
budget with the [exact router](routing.md) and sends only selected pairs to
your pointwise scorer. Each caller gets its own ordered document IDs.

## Connect a retriever

Run `python examples/streaming.py` from an installed checkout to try three
synthetic concurrent requests without a model download. For your own data,
[fit the router](routing.md#train-plan-and-run) with the same retriever, score
scale, candidate depth and reranker that you plan to serve.

The following example expects a calibrated `router.json` and a matching
cross-encoder checkpoint in `./checkpoint`. Install `ranklens-lab[neural]` for
that scorer. The asynchronous router itself uses only the standard library.

```python
import asyncio

from ranklens_lab import neural
from ranklens_lab.data import read_json
from ranklens_lab.streaming import AsyncRouter


async def main():
    model = read_json("router.json")
    scorer = neural.load_scorer("./checkpoint", batch_size=10)
    async with AsyncRouter(
        model,
        scorer,
        pairs_per_query=3,
        max_batch=16,
        max_wait_ms=5,
        max_pending=128,
        pack_size=10,
    ) as service:
        results = await asyncio.gather(
            service.rerank(
                "export", [("a", "Save a copy", 7.4), ("b", "Export to CSV", 7.3)], timeout_ms=500
            ),
            service.rerank(
                "restore",
                [("a", "Restore a backup", 9.0), ("b", "Delete data", 2.0)],
                timeout_ms=500,
            ),
        )
        for result in results:
            print(result.ranking, result.planned_pairs, result.fallback)
    print(service.stats())


asyncio.run(main())
```

For an async web application, enter one router in the application lifespan
and call `await service.rerank(...)` from each handler. Opening one router per
request prevents pooling. Keep the router on the event loop that opened it.

- **Input.** Each triple contains a request-local document ID, its text and a
  descending finite first-stage score. IDs must be unique within a request.
  Different requests can use the same IDs for different passages. Empty and
  one-item lists need no model call. The input list is copied at admission.
- **Scoring.** Supply a synchronous function from a list of `(query, text)`
  pairs to one finite number per pair, preserving order. Higher scores rank
  first. Ties keep the original order. One dedicated thread runs planning
  and scoring serially. With the default `pack_size=10`, selected pairs are
  grouped by approximate length across requests. Use `pack_size=None` to
  invoke the scorer separately for each selected query.
- **Budget.** An actual batch of size `n` has `n * pairs_per_query` scores
  available. A partial final batch receives no extra allowance. Traffic
  patterns can change the chosen depths. The cap does not bound tokens,
  latency or monetary cost when pair prices vary.
- **Calibration.** Live request IDs are temporary. Repeated query text from
  calibration is rejected by default. Set `allow_text_overlap=True` only
  for recurring live requests. Use the offline API and original IDs for
  evaluation. The benchmark checks both IDs and texts before timing.
- **Data handling.** The router exposes numeric counters and writes no
  logs. A scorer sees selected passages across the batch. Use separate
  routers for independent trust or budget boundaries. Enforce request size,
  authorization and rate limits in the application.

## Failure and overload policy

| Event | Caller behavior | Accounting |
| --- | --- | --- |
| Queue and running batch reach `max_pending` | `Overloaded` immediately. Shed load or retry with bounded backoff | `rejected` increases |
| Invalid request | `ValueError` before joining a batch | Never admitted |
| Deadline expires | `asyncio.TimeoutError` | `timed_out` increases |
| Caller cancels | Cancellation propagates to that caller | Pending work leaves the queue. Dispatched work still consumes budget |
| Scorer fails or returns invalid scores | `ScoringError` for selected queries. With `fallback=True` they receive their original ranking and `result.fallback=True` | `scoring_errors` counts affected batches. Skipped queries still succeed |
| Close | Stop accepting new work and drain admitted requests | Partial batches flush without waiting for more arrivals |

`max_wait_ms` limits collection time from the oldest admission. Time behind a
busy scorer may be longer. A request with a shorter deadline prompts early
dispatch. The timeout covers queuing and scoring. A timeout cannot interrupt
a synchronous model call. The in-flight batch continues to occupy its slots,
so repeated timeouts cannot create unbounded model concurrency. Set timeouts
inside any remote scorer and plan for a hung worker at the application level.

`stats()` returns a snapshot. After draining, `budget_pairs` is the sum of
batch caps, `planned_pairs` counts selected pairs and `attempted_pairs` counts
pairs passed into the scorer, including failed calls. If an early call fails,
later packs are never sent. The router discards partial rankings for that
batch. `scorer_calls` counts invocations, which may differ from the number of
model forward passes. `completed` includes successful fallbacks.

## Measure a burst workload

Prepare SciFact and run the [offline study](study.md#reproduce) to create
`runs/study/scifact/router.json` and the full-score cache. Then run

```sh
python scripts/stream_bench.py --dataset runs/study/scifact --model data/minilm --output runs/streaming.json
```

The [benchmark](../scripts/stream_bench.py) shuffles the 300 test queries
with seeds 42, 43 and 44. It submits bursts of 16 concurrent requests, waits
for the entire burst to finish and submits the next. Each seed runs all
three configurations in a rotating order. All arms use the same checkpoint,
a three-pair average cap and a five-millisecond collection window.

1. **Individual budgets** admit one query per batch. The model has actions
   0, 2, 5 and 10. Only skipping and the two-document prefix fit this cap.
2. **Pooled budgets** admit up to 16 requests and call the scorer per selected query.
3. **Pooled and packed** use the identical shared plan and group up to ten pairs per call.

The script checks that the two pooled arms select the same depth for every
query in each trial. It compares every returned ranking with replay of the
offline score cache. Use those two arms to measure the effect of packing.
Individual budgets spend fewer pairs and produce a different ranking policy.

Timers cover in-process request handling through the return of document IDs.
They exclude disk reads, retrieval, model loading, the initial 30-pair warm-up,
network transit and generation. Percentiles use nearest ranks within each
trial. Shared hardware and synchronized bursts can strongly affect the tails.
Measure your own arrival patterns and hardware before setting service targets.

### SciFact measurements

Each cell is the median of three trials on one RTX 4060 Laptop GPU with
the same frozen MiniLM-L6 checkpoint. Latencies are the medians of the
three per-trial percentiles. See the [nine raw trials](streaming.json).

| Policy | Pairs | Scorer calls | nDCG@10 | Queries/s | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Individual budgets | 168 | 84 | 0.6691 | 193.03 | 43.67 | 89.58 | 104.72 |
| Pooled budgets | 849 | 111 | 0.6800 | 166.35 | 95.92 | 101.68 | 101.88 |
| Pooled and packed | 849 | 94 | 0.6800 | 167.67 | 94.71 | 99.85 | 100.05 |

Pooling let the router spend more of the 900-pair cap. Across the three
orders, nDCG@10 ranged from 0.6770 to 0.6825 with pooling and held at
0.6691 with individual budgets. Higher quality cost more model work and
lowered query throughput. The offline study allocated across all 300
queries at once, so it had different choices available.

Packing reduced scorer calls for each order. All nine trials reproduced
the offline rankings for their chosen plans. **The timing evidence is
mixed.** Packed p95 reached 162.524 ms on seed 44, compared with 137.125 ms
for the same plan scored one query at a time. Three trials on one laptop
are insufficient to conclude that packing improves tail latency.

## 中文快速上手

在已安装的源码目录执行 `python examples/streaming.py`，可以看到三个并发请求共享一次
打分调用。接入已有应用时，在服务启动阶段创建一个 `AsyncRouter`，每个请求调用
`await service.rerank(问题, 候选列表, timeout_ms=500)`。候选列表中的每一项是
`(文档编号, 段落文本, 首轮分数)`，按首轮分数降序排列。文档编号只需在单个请求内唯一。

- `pairs_per_query=3` 表示每批最多打分“实际请求数 × 3”对。16 个请求共享 48 次预算，
  因此可以给部分问题多分配几个候选。
- `max_wait_ms` 控制收集时间。模型忙时，排队时间还会增加。`max_pending` 同时限制
  排队和执行中的请求总数。队列满时抛出 `Overloaded`。
- 调用方超时或取消后，已经开始的模型计算仍会计入成本。打分异常默认抛出
  `ScoringError`。显式开启 `fallback=True` 后，受影响的请求会退回原排名并带上降级标记。
- 评估拼批收益时，比较相同分配方案下的逐题打分和跨请求拼批。单独给每个问题 3 次
  预算时，模型无法选择重排前 5 或 10 篇，工作量也会变化。

[实测记录](streaming.json)来自 300 条 SciFact 测试问题，每次同时提交 16 条，
用三种顺序分别测试。共享预算后，打分对数中位数从 168 增至 849，nDCG@10
从 0.6691 增至 0.6800。相同计划下，拼批把打分函数调用次数中位数从 111 降至 94。
九次试验的排名均与各自的离线回放一致。有一次拼批的 p95 耗时达到 162.524 毫秒，
高于同一计划逐题打分的 137.125 毫秒，目前还不能断言拼批能稳定降低尾延迟。
