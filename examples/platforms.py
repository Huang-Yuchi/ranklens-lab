"""Compare synthetic exports whose stable passage IDs are shared across two systems."""

from pathlib import Path

from ranklens_lab import compare
from ranklens_lab.output import save, summary
from ranklens_lab.platforms import from_dify, from_ragflow


def main():
    keep = "Remove temporary files without deleting model weights."
    wipe = "Delete the entire folder including weights."
    dify = {
        "records": [
            {"segment": {"id": "wipe", "content": wipe}, "score": 0.84},
            {"segment": {"id": "keep", "content": keep}, "score": 0.71},
        ]
    }
    ragflow = {
        "code": 0,
        "data": {
            "total": 2,
            "chunks": [
                {"id": "keep", "content": keep, "similarity": 0.55},
                {"id": "wipe", "content": wipe, "similarity": 0.38},
            ],
        },
    }
    before, left = from_dify("q1", dify)
    after, right = from_ragflow("q1", ragflow)
    for key in left.keys() & right.keys():
        if left[key] != right[key]:
            raise ValueError("Passage identity changed across snapshots")
    corpus = left | right
    queries = [
        {
            "id": "q1",
            "query": "How do I clear cache but keep weights?",
            "qrels": {"keep": 3, "wipe": 0},
        }
    ]
    result = compare(queries, [before], [after], corpus=corpus, samples=0)
    out = Path("runs/platforms")
    save(result, out, corpus)
    print(summary(result))
    print(f"Open {out / 'index.html'}")


if __name__ == "__main__":
    main()
