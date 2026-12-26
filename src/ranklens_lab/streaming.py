"""Serve independent reranking requests through one budgeted, single-flight scorer."""

from __future__ import annotations

import asyncio
import inspect
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from uuid import uuid4

from . import routing
from .data import validate_runs
from .retrieval import Scorer


class Overloaded(RuntimeError):
    """The bounded queue has no free slot. No work was admitted."""


class ScoringError(RuntimeError):
    """The scorer failed or produced invalid results for this batch."""


@dataclass(frozen=True)
class Result:
    ranking: tuple[str, ...]
    planned_pairs: int
    fallback: bool = False


@dataclass(eq=False)
class _Request:
    query: str
    docs: tuple[str, ...]
    texts: tuple[str, ...]
    scores: list[float]
    arrival: float
    deadline: float
    future: asyncio.Future


def _milliseconds(value, field):
    if type(value) not in (int, float) or not 0 <= value <= 1e12:
        raise ValueError(f"{field} must be finite and between 0 and 1e12")
    return value / 1000


def _inputs(candidates):
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("expected a list of (id, text, score) triples")
    ids, texts, scores = [], [], []
    for item in candidates:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError("expected (id, text, score) triples")
        doc, text, score = item
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty document text")
        ids.append(doc)
        texts.append(text)
        scores.append(score)
    try:
        validate_runs([dict(id="request", ranking=ids, scores=scores)])
        if scores and not math.isfinite(scores[0] - scores[-1]):
            raise ValueError("non-finite score range")
    except OverflowError as exc:
        raise ValueError("score exceeds float range") from exc
    return tuple(ids), tuple(texts), scores


class AsyncRouter:
    """Single-use async context manager for one event loop and a synchronous scorer.

    Every dispatched batch has a cap of pairs_per_query times its actual size.
    A timeout stops waiting. It cannot interrupt a running scorer. Closing rejects
    new requests and drains previously accepted work.
    """

    def __init__(
        self,
        model: dict,
        scorer: Scorer,
        *,
        pairs_per_query: int = 3,
        max_batch: int = 16,
        max_wait_ms: float = 5,
        max_pending: int = 128,
        pack_size: int | None = 10,
        fallback: bool = False,
        allow_text_overlap: bool = False,
    ):
        routing._check_model(model)
        if not callable(scorer) or any(
            inspect.iscoroutinefunction(f) or inspect.isasyncgenfunction(f)
            for f in (scorer, scorer.__call__)
        ):
            raise ValueError("scorer must be a synchronous callable")
        if type(max_batch) is not int or max_batch < 1:
            raise ValueError("max_batch must be a positive integer")
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        if pack_size is not None and (type(pack_size) is not int or pack_size < 1):
            raise ValueError("pack_size must be a positive integer or None")
        if type(pairs_per_query) is not int or pairs_per_query < 0:
            raise ValueError("pairs_per_query must be a nonnegative integer")
        if type(fallback) is not bool or type(allow_text_overlap) is not bool:
            raise ValueError("fallback and allow_text_overlap must be booleans")
        self._model = deepcopy(model)
        self._seen = set(model["fitted_queries"])
        self._allow_text_overlap = allow_text_overlap
        self._scorer = scorer
        self._rate = pairs_per_query
        self._batch = min(max_batch, max_pending)
        self._wait = _milliseconds(max_wait_ms, "max_wait_ms")
        self._capacity = max_pending
        self._pack = pack_size
        self._fallback = fallback
        self._queue: deque[_Request] = deque()
        self._worker = None
        self._closing = False
        self._active = 0
        self._counts = dict.fromkeys(
            (
                "admitted",
                "rejected",
                "timed_out",
                "cancelled",
                "completed",
                "failed",
                "fallbacks",
                "batches",
                "budget_pairs",
                "planned_pairs",
                "attempted_pairs",
                "scorer_calls",
                "scoring_errors",
            ),
            0,
        )

    async def __aenter__(self) -> AsyncRouter:
        if self._worker or self._closing:
            raise RuntimeError("router cannot be reopened")
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._worker = self._loop.create_task(self._run())
        return self

    async def __aexit__(self, *args):
        await self.aclose()

    async def aclose(self):
        """Stop accepting, flush partial batches and wait for the scorer."""
        self._closing = True
        if self._worker:
            self._wake.set()
            await asyncio.shield(self._worker)

    def stats(self) -> dict[str, int]:
        """Snapshot on the owning loop. Pair usage updates once a batch finishes."""
        return dict(self._counts, queued=len(self._queue), in_flight=self._active)

    async def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str, float]],
        *,
        timeout_ms: float | None = None,
    ) -> Result:
        """Submit descending (local document ID, text, first-stage score) triples."""
        if not self._worker or self._closing or asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("use an open AsyncRouter on its owning loop")
        now = self._loop.time()
        if self._active + len(self._queue) >= self._capacity:
            self._counts["rejected"] += 1
            raise Overloaded("router capacity reached")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("expected non-empty query text")
        if not self._allow_text_overlap and self._seen.intersection(routing._queries({"q": query})):
            raise ValueError("calibration and inference query texts overlap")
        deadline = math.inf if timeout_ms is None else now + _milliseconds(timeout_ms, "timeout_ms")
        job = _Request(query, *_inputs(candidates), now, deadline, self._loop.create_future())
        self._counts["admitted"] += 1
        self._queue.append(job)
        self._wake.set()
        timer = (
            self._loop.call_at(deadline, self._expire, job, True)
            if timeout_ms is not None
            else None
        )
        try:
            return await job.future
        except asyncio.CancelledError:
            if job.future.cancelled():
                self._counts["cancelled"] += 1
            raise
        finally:
            if timer:
                timer.cancel()
            if job in self._queue:
                self._queue.remove(job)
                self._wake.set()

    def _expire(self, job, scheduled=False):
        if not job.future.done() and (scheduled or job.deadline <= self._loop.time()):
            self._counts["timed_out"] += 1
            job.future.set_exception(asyncio.TimeoutError("rerank request timed out"))

    def _prune(self):
        # Keep expired payloads out of the coroutine frame while the worker is idle.
        for job in self._queue:
            self._expire(job)
        self._queue = deque(r for r in self._queue if not r.future.done())

    async def _next_batch(self):
        while True:
            self._wake.clear()
            self._prune()
            if not self._queue:
                if self._closing:
                    return []
                await self._wake.wait()
                continue
            end = self._queue[0].arrival + self._wait
            # Avoid holding a short-deadline request until its deadline.
            if (
                self._closing
                or len(self._queue) >= self._batch
                or end <= self._loop.time()
                or any(job.deadline <= end for job in self._queue)
            ):
                return [self._queue.popleft() for _ in range(min(len(self._queue), self._batch))]
            timer = self._loop.call_at(end, self._wake.set)
            try:
                await self._wake.wait()
            finally:
                timer.cancel()

    async def _run(self):
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ranklens")
        try:
            while batch := await self._next_batch():
                self._active = len(batch)
                self._counts["batches"] += 1
                self._counts["budget_pairs"] += self._rate * len(batch)
                try:
                    results, usage = await self._loop.run_in_executor(pool, self._score, batch)
                    for name, value in usage.items():
                        self._counts[name] += value
                except Exception:
                    # No scorer exception or other request's contents reach a caller.
                    results = [RuntimeError("batch planning failed") for _ in batch]
                for job, result in zip(batch, results, strict=True):
                    self._expire(job)
                    if job.future.done():
                        continue
                    if isinstance(result, Exception):
                        self._counts["failed"] += 1
                        job.future.set_exception(result)
                    else:
                        self._counts["completed"] += 1
                        self._counts["fallbacks"] += int(result.fallback)
                        job.future.set_result(result)
                self._active = 0
                del batch, job, results, result
        finally:
            self._closing = True
            pool.shutdown(wait=False)

    def _score(self, batch):
        # Scope all IDs to this batch. Never merge passages by customer-provided ID.
        namespace = uuid4().hex
        queries, corpus, rows, original = {}, {}, [], {}
        for index, job in enumerate(batch):
            key = f"{namespace}/{index:08d}"
            queries[key] = job.query
            docs = [f"{index}/{i}" for i in range(len(job.docs))]
            corpus.update(zip(docs, job.texts, strict=True))
            original.update(zip(docs, job.docs, strict=True))
            rows.append(dict(id=key, ranking=docs, scores=job.scores))
        gains = routing.predict(
            self._model, queries, rows, allow_text_overlap=self._allow_text_overlap
        )
        plan = routing.allocate(gains, budget=self._rate * len(rows))
        usage = dict(planned_pairs=sum(plan.values()), attempted_pairs=0, scorer_calls=0)

        def counted(pairs):
            usage["attempted_pairs"] += len(pairs)
            usage["scorer_calls"] += 1
            return self._scorer(pairs)

        try:
            ranked = routing.execute(corpus, queries, rows, counted, plan, pack_size=self._pack)
        except (Exception, asyncio.CancelledError):
            usage["scoring_errors"] = 1
            outcomes = []
            for job, row in zip(batch, rows, strict=True):
                depth = plan[row["id"]]
                if depth and not self._fallback:
                    outcomes.append(ScoringError("reranking unavailable"))
                else:
                    outcomes.append(Result(job.docs, depth, fallback=bool(depth)))
            return outcomes, usage
        return [
            Result(tuple(original[doc] for doc in row["ranking"]), row["scored_pairs"])
            for row in ranked
        ], usage
