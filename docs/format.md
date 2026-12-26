# Data contracts and evaluation

All files use UTF-8 JSON Lines, one object per nonblank line. Keep IDs as
nonempty strings with no surrounding whitespace. Duplicate object keys,
duplicate record IDs, invalid grades and nonfinite scores are errors.

| File | Required fields | Notes |
| --- | --- | --- |
| Corpus | `id`, `text` | One row per document or chunk. Use stable IDs. |
| Queries | `id`, `query`, `qrels` | Search and rerank can omit qrels. Evaluation and mining require them. |
| Run | `id`, `ranking` | Unique document IDs in best-first order. An empty list represents no result. |
| Hints | `id`, `doc_id` | Possible positive. Flags and withholds a candidate without granting credit. |
| Reviews | `id`, `doc_id`, `grade` | One decision per pair. Grades are integers 0–3. |
| Dense vectors | `id`, `vector` | Same encoder, same dimension, finite nonzero norm. |

A minimal judged query, ranked run and hint, in **separate** files

```jsonl
{"id":"p1","query":"Reset password","qrels":{"faq":3,"policy":0}}
{"id":"p1","ranking":["guide","faq","policy"],"scores":[8.9,8.1,4.0],"latency_ms":16.2}
{"id":"p1","doc_id":"guide"}
```

Both runs must cover precisely the same query IDs as the judgments. When a
corpus is supplied, all referenced document IDs must exist. Optional scores
must be aligned and nonincreasing. Ties retain the supplied order. Use the
same retrieval depth for fair comparisons. Reranking a prefix preserves
the tail and omits mixed-scale scores.

## Walk through the built-in example

Run these from an installed checkout. The commands use short paths relative
to the current directory and replace earlier output files of the same name.
Use a new directory for each independent experiment.

```sh
ranklens-lab demo --out runs/demo
ranklens-lab review --queries runs/demo/inputs/queries.jsonl --corpus runs/demo/inputs/corpus.jsonl --reviews runs/demo/inputs/reviews.jsonl --output runs/revised.jsonl
ranklens-lab compare --queries runs/revised.jsonl --corpus runs/demo/inputs/corpus.jsonl --baseline runs/demo/inputs/baseline.jsonl --candidate runs/demo/inputs/candidate.jsonl -k 1 --out runs/revised
```

The original report shows two losses. The illustrated independent decision
adds another relevant document to the learning-rate query. Only one loss
remains, without changing the retrieval results. Review both systems' pooled
candidates to reduce selection bias. See [blind review](review.md).

### Mine training data

On the toy data you can inspect the mechanics with

```sh
ranklens-lab mine --queries runs/revised.jsonl --corpus runs/demo/inputs/corpus.jsonl --run runs/demo/inputs/candidate.jsonl --hints runs/demo/inputs/hints.jsonl --out runs/mined
ranklens-lab train --pairs runs/mined/pairs.jsonl --output runs/model.json
```

For each query, the miner pairs positives with the highest-ranked explicitly
irrelevant results, up to `--limit` (3 by default). It blocks exact normalized
aliases of known positives or hints for the same normalized query.
`queue.jsonl` lists uncertain cases for review. A queue entry is a lead,
not a label. Export grades from the HTML report to get the review schema.

`--allow-unjudged` explicitly permits weak negatives and marks them in
`pairs.jsonl`. Hinted or positive aliases stay blocked. A mislabeled negative
can penalize a valid answer. Never mine from a final evaluation split.
[The Python example](../examples/workflow.py) uses separate questions.

## What do scores mean?

Each grade above zero is relevant. An unjudged result receives zero gain in
evaluation, but does not become a confirmed negative. Grouping and labels
follow the supplied IDs. There is no hidden translation, answer generation
or semantic judge.

- **Hit@k** counts queries with at least one positive in the first k.
- **Recall@k** divides retrieved positives by all known positives per query.
- **Precision@k** divides retrieved positives by k even for a short list.
- **MRR@k** uses the reciprocal rank of the first positive, or zero.
- **nDCG@k** uses exponential gain (2^grade − 1) and log2(rank + 1) discount,
  divided by ideal DCG at the same depth.
- The report averages per-query scores over queries with positive labels.
  Use `qrels: {}` for verified no-answer queries only. Rows without a positive
  are reported separately as `unanswerable`. False return rate is the fraction
  of these rows with any returned document. Exclude unassessed queries.
- A **lost** query moves from a hit to no hit at the chosen cutoff.
  A drop from rank 1 to 2 is still a hit at k=5. Use k=1 for first-result
  regressions. Use nDCG or MRR to measure movement within k.
- Deltas are candidate minus baseline. Percentile intervals resample paired
  per-query differences with replacement, 1,000 draws by default. The unit
  of inference is the query, not the training seed. Correlated query variants
  can make intervals too narrow. Use `--samples 0` to skip.
- P50 and P95 use nearest ranks and appear only for fully timed runs.
  Record the same boundaries on both sides. Cost has no bootstrap interval.

## CI gates

```sh
ranklens-lab compare --queries queries.jsonl --baseline old.jsonl --candidate new.jsonl -k 1 --max-lost 3 --min-ndcg-delta -0.005 --max-p95-ms 150 --out runs/ci
```

Exit 0 means the command succeeded and all requested checks passed. Exit 1
means a release gate failed. The report still exists. Exit 2 indicates a
command, file or validation error. Missing measurements required by a gate
fail the check. Set thresholds on prior data before evaluating a release.

The [included workflow](../.github/workflows/ci.yml) runs a regression gate
on the public demo and sends the aggregate summary to GitHub Actions. To check
your own system, generate aligned runs before the comparison step. Keep
private reports off public CI. The fixture only tests the mechanics.
