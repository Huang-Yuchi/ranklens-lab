"""Three concurrent requests share one four-pair scorer call. No model download."""

import asyncio

from ranklens_lab.routing import fit_router
from ranklens_lab.streaming import AsyncRouter


def calibration():
    # The scorer helped ambiguous queries but broke confident hits in this fixture.
    dev = [
        dict(id="dev-1", query="delivery", qrels={"b": 1}),
        dict(id="dev-2", query="refund", qrels={"a": 1}),
    ]
    first = [
        dict(id="dev-1", ranking=["a", "b"], scores=[5, 5]),
        dict(id="dev-2", ranking=["a", "b"], scores=[9, 1]),
    ]
    full = [dict(id=row["id"], ranking=["b", "a"], scores=[2, 1]) for row in first]
    return fit_router(dev, first, full, depths=[2], k=1)


def scorer(pairs):
    # Replace with neural.load_scorer(...) and recalibrate for real traffic.
    return [int(q in passage) for q, passage in pairs]


async def main():
    # IDs belong to each request. Identical IDs can refer to unrelated documents.
    async with AsyncRouter(calibration(), scorer, pairs_per_query=2, max_batch=3) as service:
        results = await asyncio.gather(
            service.rerank("shipping", [("a", "Home", 5), ("b", "Free shipping", 5)]),
            service.rerank("billing", [("a", "View billing", 9), ("b", "All plans", 1)]),
            service.rerank("returns", [("a", "About us", 5), ("b", "Free returns", 5)]),
        )
    print(results)
    print(service.stats())
    if [r.ranking[0] for r in results] != ["b", "a", "b"] or service.stats()["scorer_calls"] != 1:
        raise RuntimeError("unexpected microbatch result")


if __name__ == "__main__":
    asyncio.run(main())
