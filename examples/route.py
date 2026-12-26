"""Run a small, synthetic budget experiment on a laptop with no model downloads."""

from ranklens_lab.routing import execute, fit_router, plan


def main():
    # The calibration set has two patterns. Ambiguous queries benefit from
    # reordering, while confident first-stage hits would be displaced.
    labels, first, full = [], [], []
    for i in range(12):
        key = f"dev-{i}"
        ambiguous = i % 2 == 0
        labels.append(dict(id=key, query=f"article {i}", qrels={"b" if ambiguous else "a": 1}))
        first.append(dict(id=key, ranking=["a", "b"], scores=[9, 8.9 if ambiguous else 1]))
        full.append(dict(id=key, ranking=["b", "a"], scores=[2, 1]))
    router = fit_router(labels, first, full, depths=[2])

    # No relevance labels or second-stage scores enter the decision.
    new = {"one": "reset device", "two": "export file", "three": "rename folder"}
    run = [
        dict(id=q, ranking=["a", "b"], scores=[9, second])
        for q, second in zip(new, [1, 8.9, 5], strict=True)
    ]
    chosen = plan(router, new, run, budget=2)
    print("Pairs allocated", chosen)
    documents = {"a": "Rename a folder or reset a device", "b": "Export a file"}
    calls = []

    def scorer(pairs):
        # Substitute neural.load_scorer(...) here for a real pointwise model.
        calls.extend(pairs)
        return [len(set(q.split()) & set(doc.lower().split())) for q, doc in pairs]

    result = execute(documents, new, run, scorer, chosen, pack_size=8)
    print("Pairs scored", len(calls))
    print("Top documents", {r["id"]: r["ranking"][0] for r in result})
    if len(calls) != 2 or chosen["two"] != 2 or result[1]["ranking"][0] != "b":
        raise RuntimeError("Unexpected allocation or ranking")


if __name__ == "__main__":
    main()
