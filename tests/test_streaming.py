"""Black-box checks for request isolation, hard budgets and lifecycle behavior."""

import asyncio
import json
import threading
from pathlib import Path

import pytest

from ranklens_lab.routing import fit_router
from ranklens_lab.streaming import AsyncRouter, Overloaded, Result, ScoringError


def model():
    return fit_router(
        [dict(id="dev", query="train", qrels={"b": 1})],
        [dict(id="dev", ranking=["a", "b"], scores=[2, 1])],
        [dict(id="dev", ranking=["b", "a"], scores=[2, 1])],
        depths=[2],
        k=1,
    )


CANDIDATES = [("a", "no", 2), ("b", "yes", 1)]
REVERSED = Result(("b", "a"), 2)
SKIPPED = Result(("a", "b"), 0)


def scorer(pairs):
    return [int(doc == "yes") for _, doc in pairs]


def run(coro):
    async def bounded():
        return await asyncio.wait_for(coro, timeout=10)

    return asyncio.run(bounded())


@pytest.mark.parametrize("pack", [None, 1, 3, 10])
def test_request_local_ids_isolate_documents_with_repeated_query_text(pack):
    calls = []

    def record(pairs):
        calls.append(pairs)
        return scorer(pairs)

    async def main():
        async with AsyncRouter(model(), record, pack_size=pack, max_batch=4) as service:
            result = await asyncio.gather(
                service.rerank("same", CANDIDATES),
                service.rerank("same", [("a", "yes", 4), ("b", "no", 2)]),
                service.rerank("same", []),
                service.rerank("same", CANDIDATES + [("c", "yes", 0)]),
            )
            assert result == [
                REVERSED,
                Result(("a", "b"), 2),
                Result((), 0),
                Result(("b", "a", "c"), 2),
            ]
        stats = service.stats()
        assert stats["batches"] == 1
        assert stats["planned_pairs"] == stats["attempted_pairs"] == 6
        assert stats["scorer_calls"] == len(calls)
        if pack:
            assert max(map(len, calls)) <= pack
        else:
            assert list(map(len, calls)) == [2, 2, 2]
        assert "same" not in str(stats)

    run(main())


def test_budget_is_per_actual_batch_including_short_tail():
    async def main():
        async with AsyncRouter(model(), scorer, pairs_per_query=1, max_batch=3) as service:
            rows = await asyncio.gather(*(service.rerank(str(i), CANDIDATES) for i in range(7)))
        assert rows == [REVERSED, SKIPPED, SKIPPED] * 2 + [SKIPPED]
        stats = service.stats()
        assert stats["budget_pairs"] == 7
        assert stats["attempted_pairs"] == 4
        assert stats["batches"] == 3

    run(main())


def test_frozen_snapshot_and_graceful_close_drain_admitted_requests():
    async def main():
        checkpoint = model()
        router = AsyncRouter(checkpoint, scorer, max_wait_ms=60_000)
        checkpoint.clear()
        docs = CANDIDATES.copy()
        with pytest.raises(RuntimeError):
            await router.rerank("live", docs)
        async with router:
            pending = asyncio.create_task(router.rerank("live", docs))
            await asyncio.sleep(0)
            assert router.stats()["queued"] == 1
            docs.clear()
            await asyncio.gather(router.aclose(), router.aclose())
        assert await pending == REVERSED
        with pytest.raises(RuntimeError):
            await router.rerank("live", CANDIDATES)
        with pytest.raises(RuntimeError):
            await router.__aenter__()

    run(main())


def test_short_deadline_flushes_early_and_zero_deadline_spends_nothing():
    async def main():
        async with AsyncRouter(model(), scorer, max_wait_ms=60_000) as router:
            with pytest.raises(asyncio.TimeoutError):
                await router.rerank("zero", CANDIDATES, timeout_ms=0)
            assert await router.rerank("now", CANDIDATES, timeout_ms=5000) == REVERSED
        assert router.stats()["attempted_pairs"] == 2
        assert router.stats()["timed_out"] == 1

    run(main())


def test_cancelled_pending_request_releases_queue_slot_and_spends_nothing():
    async def main():
        async with AsyncRouter(model(), scorer, max_wait_ms=60_000, max_pending=2) as service:
            pending = asyncio.create_task(service.rerank("first", CANDIDATES))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert service.stats()["queued"] == 0
            rows = await asyncio.gather(*(service.rerank("x", CANDIDATES) for _ in range(2)))
        assert rows == [REVERSED, REVERSED]
        assert service.stats()["cancelled"] == 1
        assert service.stats()["attempted_pairs"] == 4

    run(main())


def test_backpressure_timeout_and_abandoned_inflight_work_are_counted():
    async def main():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def gated(pairs):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise RuntimeError("blocked event loop")
            return scorer(pairs)

        async with AsyncRouter(model(), gated, max_batch=1, max_pending=2) as router:
            task = asyncio.create_task(router.rerank("active", CANDIDATES))
            try:
                await started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                pending = asyncio.create_task(router.rerank("waiting", CANDIDATES, timeout_ms=100))
                await asyncio.sleep(0)
                with pytest.raises(Overloaded):
                    await router.rerank("refused", CANDIDATES)
                with pytest.raises(asyncio.TimeoutError):
                    await pending
                assert router.stats()["in_flight"] == 1
            finally:
                release.set()
            assert await router.rerank("next", CANDIDATES) == REVERSED
        stats = router.stats()
        assert stats["cancelled"] == stats["timed_out"] == stats["rejected"] == 1
        assert stats["completed"] == 1
        assert stats["admitted"] == 3
        assert stats["attempted_pairs"] == 4

    run(main())


def test_expired_caller_does_not_abort_a_sibling_or_allow_parallel_model_calls():
    async def main():
        release = threading.Event()

        def gated(pairs):
            if not release.wait(5):
                raise RuntimeError("blocked event loop")
            return scorer(pairs)

        async with AsyncRouter(model(), gated, max_batch=2, max_pending=2) as router:
            expiring = asyncio.create_task(router.rerank("cancel", CANDIDATES, timeout_ms=100))
            other = asyncio.create_task(router.rerank("sibling", CANDIDATES))
            try:
                with pytest.raises(asyncio.TimeoutError):
                    await expiring
                with pytest.raises(Overloaded):
                    await router.rerank("retry", CANDIDATES)
                assert not other.done()
            finally:
                release.set()
            assert await other == REVERSED
        assert router.stats()["attempted_pairs"] == 4
        assert router.stats()["completed"] == router.stats()["timed_out"] == 1

    run(main())


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("error", ["raise", "length", "nonfinite", "cancel"])
def test_scorer_failure_handling_is_explicit_and_worker_recovers(error, fallback):
    calls = 0

    def unreliable(pairs):
        nonlocal calls
        calls += 1
        if calls > 1:
            return scorer(pairs)
        if error == "raise":
            raise OSError("private text")
        if error == "cancel":
            raise asyncio.CancelledError()
        return [] if error == "length" else [float("nan")] * len(pairs)

    async def main():
        async with AsyncRouter(
            model(), unreliable, fallback=fallback, max_batch=3, pack_size=2
        ) as router:
            a, b, c = await asyncio.gather(
                router.rerank("one", CANDIDATES),
                router.rerank("two", []),
                router.rerank("three", CANDIDATES),
                return_exceptions=True,
            )
            assert b == Result((), 0)
            if fallback:
                assert a == c == Result(("a", "b"), 2, True)
            else:
                assert all(isinstance(e, ScoringError) and "private" not in str(e) for e in (a, c))
            assert await router.rerank("recover", CANDIDATES) == REVERSED
        stats = router.stats()
        assert stats["fallbacks"] == (2 if fallback else 0)
        assert stats["failed"] == (0 if fallback else 2)
        assert stats["scoring_errors"] == 1
        assert stats["planned_pairs"] == 6
        assert stats["attempted_pairs"] == 4

    run(main())


def test_reject_bad_requests_before_batching():
    async def main():
        async with AsyncRouter(model(), scorer) as router:
            for bad in (
                None,
                [("id", "text")],
                [("x", " ", 2)],
                CANDIDATES * 2,
                CANDIDATES[::-1],
                [("x", "text", float("inf"))],
                [("x", "text", 10**500)],
                [("a", "x", 1e308), ("b", "y", -1e308)],
            ):
                with pytest.raises(ValueError):
                    await router.rerank("valid", bad)
            with pytest.raises(ValueError, match="overlap"):
                await router.rerank(" Ｔrain ", CANDIDATES)
            with pytest.raises(ValueError):
                await router.rerank(" ", CANDIDATES)
            with pytest.raises(ValueError):
                await router.rerank("positive", CANDIDATES, timeout_ms=-1)
            assert router.stats()["admitted"] == 0
        async with AsyncRouter(
            model(), scorer, allow_text_overlap=True, pairs_per_query=0
        ) as router:
            assert await router.rerank("train", CANDIDATES) == SKIPPED
            assert router.stats()["scorer_calls"] == 0

    run(main())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_batch": 0},
        {"max_pending": True},
        {"pack_size": False},
        {"max_wait_ms": float("nan")},
        {"pairs_per_query": -1},
        {"fallback": "yes"},
        {"allow_text_overlap": 1},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        AsyncRouter(model(), scorer, **kwargs)


def test_refuse_async_backend_before_serving():
    class AsyncScorer:
        async def __call__(self, pairs):
            return scorer(pairs)

    for backend in (AsyncScorer(), AsyncScorer().__call__, None):
        with pytest.raises(ValueError, match="synchronous"):
            AsyncRouter(model(), backend)


def test_cancelling_close_waiter_still_drains_admitted_requests():
    async def main():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def gated(pairs):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(5):
                raise RuntimeError("blocked event loop")
            return scorer(pairs)

        async with AsyncRouter(model(), gated, max_batch=1) as service:
            running = asyncio.create_task(service.rerank("one", CANDIDATES))
            pending = asyncio.create_task(service.rerank("two", CANDIDATES))
            try:
                await started.wait()
                closing = asyncio.create_task(service.aclose())
                await asyncio.sleep(0)
                closing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await closing
                with pytest.raises(RuntimeError):
                    await service.rerank("too late", CANDIDATES)
            finally:
                release.set()
        assert await running == await pending == REVERSED
        assert service.stats()["completed"] == 2

    run(main())


def test_published_burst_trials_match_the_budget_and_replay():
    artifact = Path(__file__).resolve().parents[1] / "docs/streaming.json"
    data = json.loads(artifact.read_text(encoding="utf8"))
    assert data["dataset"] == "scifact"
    assert data["burst"] == 16 and data["pairs_per_query"] == 3
    assert len(data["trials"]) == 9
    for seed in (42, 43, 44):
        arms = {
            (row["max_batch"], row["pack"]): row for row in data["trials"] if row["seed"] == seed
        }
        assert arms.keys() == {(1, None), (16, None), (16, 10)}
        for (width, _), row in arms.items():
            assert row["changed_vs_replay"] == 0
            counts = row["counts"]
            assert counts["admitted"] == counts["completed"] == row["judged"] == 300
            assert (
                counts["attempted_pairs"]
                == counts["planned_pairs"]
                <= counts["budget_pairs"]
                == 900
            )
            assert counts["batches"] == (300 if width == 1 else 19)
            assert counts["scoring_errors"] == counts["fallbacks"] == counts["failed"] == 0
            assert row["queries_per_second"] == pytest.approx(300 / row["seconds"], abs=0.001)
            latency = row["latency_ms"]
            assert 0 < latency["p50"] <= latency["p95"] <= latency["p99"]
        pooled, packed = arms[16, None], arms[16, 10]
        assert pooled["counts"]["attempted_pairs"] == packed["counts"]["attempted_pairs"]
        assert pooled["ndcg10"] == packed["ndcg10"]
