# Compare chunk sizes without losing judgments

Changing the length of a chunk changes its ID. Label a passage in the
original source once and use `chunk` to find every window that contains
the entire passage. Rebuild the corpus and query file together for each
configuration.

## Tiny reproducible example

Save one JSON object per line in `sources.jsonl`. Keep the original text
exactly as it appeared when you labeled it.

```json
{"id":"notes","text":"👀查学习率，不用猜！"}
```

Save the following in `evidence.jsonl`.

```json
{"id":"q1","query":"查什么？","evidence":[{"source_id":"notes","start":2,"end":5,"text":"学习率","grade":3}]}
{"id":"q2","query":"How do I update the driver?","evidence":[]}
```

Run both settings against the same inputs.

```bash
ranklens-lab chunk --sources sources.jsonl --evidence evidence.jsonl --size 6 --overlap 4 --out windows6
ranklens-lab chunk --sources sources.jsonl --evidence evidence.jsonl --size 8 --overlap 2 --out windows8
ranklens-lab search --corpus windows6/corpus.jsonl --queries windows6/queries.jsonl --output windows6/run.jsonl
ranklens-lab search --corpus windows8/corpus.jsonl --queries windows8/queries.jsonl --output windows8/run.jsonl
```

Each folder receives its own `corpus.jsonl` and `queries.jsonl`. The first
configuration gives `q1` two matching chunks, `notes#0-6` and `notes#2-8`.
In the second configuration only `notes#0-8` contains that evidence. The
first query can therefore reach full evidence coverage with one result
under either policy, even though the chunk-level recall differs.

## Annotation rules

- Count Unicode code points in the decoded string. `start` is zero-based
  and `end` is exclusive. Python's `source[start:end]` must equal `text`
  exactly. The emoji above occupies one Python character. A raw UTF-16
  offset from JavaScript would count it twice.
- Use `grade` from 1 to 3, default 1. A chunk covering multiple spans gets
  the maximum grade. Spans can point to different documents. Use an
  explicit empty list for an unanswerable query. Keep unlabeled questions
  out of the evaluation set.
- To pin the entire source, copy its `source_sha256` into each evidence
  object. This optional value is the lowercase hexadecimal SHA-256 digest
  of the decoded source text encoded as UTF-8, with no normalization.
  Each generated corpus row includes the digest. Without a digest, validation
  checks only the labeled slice. Freeze source snapshots for comparisons.
- The stride equals `size - overlap`. Whitespace-only windows are omitted.
  If even one span crosses a boundary and never fits in a single window,
  the command fails before writing either result. Increase size or overlap,
  or register the failed configuration separately. Never remove just the
  difficult queries from one run.

## Compare the same evidence under a fixed budget

Use each run's matching source files. The ordinary `compare` command
expects both runs to share document IDs. For changed chunk boundaries,
use `span_coverage` to align results by query ID.

```python
from pathlib import Path

from ranklens_lab import read_jsonl
from ranklens_lab.evidence import span_coverage


def evaluate(folder):
    root = Path(folder)
    return span_coverage(
        read_jsonl(root / "corpus.jsonl"),
        read_jsonl(root / "queries.jsonl"),
        read_jsonl(root / "run.jsonl"),
        k=5,
        budget=8,
    )


before, after = evaluate("windows6"), evaluate("windows8")
assert before.keys() == after.keys()
for qid in before:
    print(qid, before[qid], after[qid])
```

The helper counts the fraction of a query's distinct evidence spans covered
at least once. It skips unanswerable questions. Alternative valid passages
are counted separately, so this measure describes breadth of evidence.
Use a hit metric when any one answer suffices.

It stops at `k` or immediately before the next whole chunk would exceed
`budget`. Overlapping text counts each time it enters the context.
This budget counts characters. For model-specific token costs, measure
tokenized context lengths separately. A budget smaller than the first
chunk yields zero coverage.
