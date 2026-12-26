# Can a router travel to another domain?

## Fixed evaluation design

Use the v0.3 data pipeline and model. Fit one router on the pooled **calibration**
splits of SciFact, NFCorpus and FiQA. Prefix query IDs with the collection name.
Use all eligible calibration examples with equal weight, the same seven features,
ridge penalty 20 and prefix options 0, 2, 5 and 10. Reject normalized query text
overlap with the targets. Keep this model frozen.

Test on the official [BEIR](https://github.com/beir-cellar/beir/wiki/Datasets-available)
ArguAna and SCIDOCS splits. Never fit or pick a hyperparameter on either.
Build BM25 top ten after excluding a document with the query's own ID, following
[BEIR evaluation](https://github.com/beir-cellar/beir/blob/main/beir/retrieval/evaluation.py).
Use the same frozen MS MARCO MiniLM-L6 checkpoint and 256-token pair limit.
Count each query with a positive judgment even if no relevant document was retrieved.

## Comparison

Partition by a deterministic shuffle of sorted query IDs (seed 42), **30 queries
per batch**, keeping the last short batch. Each batch may spend at most three
times its size in pair scores. No pooling unused credits across batches.
Optimize each batch with exact DP. Primary endpoint is mean query nDCG@10.
Compare transferred routing against fixed top three and smallest BM25 top-two
gap first (full prefixes while affordable). For context include unchanged
BM25, unrestricted full reranking, random full prefixes and an unattainable
oracle that uses labels to choose among 0, 2, 5 and 10. The oracle answers
how much headroom remains for those specific actions.

Resample entire batches with replacement, keeping methods paired and weighting
queries equally within the resampled population. Report 8,000 bootstrap draws,
seed 42, percentile **98.75%** intervals for the four preselected comparisons
(Bonferroni family of two controls × two datasets). These are approximate,
conditional on one calibration model and the realized batches. Repartition with
seeds 0–29 to describe sensitivity to grouping. The same queries recur. These
30 partitions do not supply 30 independent test sets.

Keep unfavorable outcomes and unused budget in the table. Publish numeric
per-query outcomes only. No production latency inference from score counts.
