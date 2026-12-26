# How much reranking is worth paying for?

We used the [BEIR SciFact archive](https://github.com/beir-cellar/beir/wiki/Datasets-available)
to compare a BM25 run with a fine-tuned BERT cross-encoder on the **same ten
documents per query**. A wrong first result can mean the correct document is
lower down, or it can be missing altogether. Only the first case is fixable by
a reranker.

## What happened

For seed 42, reranking ten documents fixed 33 first-place misses and lost 30
hits. The nDCG@10 change from BM25 was +0.0051 with a paired query bootstrap
interval of [−0.0214, +0.0312]. Some easy lexical matches got worse. We then
tried keeping the original order when the first BM25 score exceeded or equaled
the second plus 5, and scoring only the first five documents otherwise.

**This is an exploratory follow-up.** We had already inspected the first
test run. Two further training seeds measure sensitivity to initialization and
order on the same queries. They do not supply two additional test sets.
Validate the threshold on another development split before using it elsewhere.

| Policy | Scored pairs per 300 queries | Hit@1 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0 | 53.33% | 0.6276 | 0.6617 |
| BERT top 10 | 3,000 | 53.44% | 0.6318 | 0.6635 |
| BERT top 5 | 1,500 | 56.67% | 0.6504 | 0.6774 |
| BERT top 10 with margin 5 | 1,540 | 59.11% | 0.6665 | 0.6901 |
| BERT top 5 with margin 5 | 770 | 60.22% | 0.6710 | 0.6928 |

Unweighted means across three seeds. The two middle ablations replay saved
scores. BM25, full reranking and selective top-five reranking ran end to end.
The selective policy skipped 146 queries and scored 154 × 5 pairs, 74.3%
fewer than scoring all ten. All policies kept the initial pool, so Hit@10
stayed at 81.00% and Recall@10 at 79.09%. The other 57 queries had no
labeled positive in that pool.

| Seed | Full top 10 nDCG | Full gains / losses at 1 | Selective top 5 nDCG | Selective gains / losses at 1 | P95 full / selective (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.6668 | 33 / 30 | 0.6908 | 29 / 10 | 73.51 / 42.08 |
| 11711 | 0.6751 | 42 / 34 | 0.6918 | 33 / 12 | 73.34 / 44.12 |
| 2026 | 0.6484 | 36 / 46 | 0.6958 | 32 / 10 | 62.99 / 39.18 |

Times include saved per-query BM25 search plus measured online reranking,
including tokenization. They exclude indexing, model load and network serving.
One sequential pass per configuration on a Windows RTX 4060 Laptop 8 GB.
No warm-up correction or concurrency test. Hardware, cache and run order
can affect the result. Pair count is the reproducible cost proxy.

### An instructive failure

The nine-feature linear ranker reached **0.4895** nDCG@10. Distilling the
seed-42 teacher into the same architecture reached **0.5118**. Both were below
BM25. The two students used identical training data and linear initialization.
Do not replace a good baseline just because training loss fell. For a
deployment decision compare against a strong off-the-shelf reranker as well.

## Reproduce the experiment

1. Obtain [scifact.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip)
   from BEIR under the applicable dataset terms. The script verifies the
   archive digest. It reads only the expected files without extracting them.
2. From an installed checkout, run the CPU example below. Use a new output
   directory for each run.

```sh
python scripts/scifact.py scifact.zip --out runs/cpu
```

3. For the neural run, install the [training extra](training.md). Provide a
   local [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased)
   checkpoint with config, vocabulary and safetensors, or use its Hub ID.
   Downloading a model may require network access. The abbreviated commands
   below assume the local folder is called `bert-base-uncased`.

```sh
python scripts/scifact.py scifact.zip --base-model ./bert-base-uncased --seed 42 --out runs/s42 --distill
python scripts/scifact.py scifact.zip --base-model ./bert-base-uncased --seed 11711 --out runs/s11711
python scripts/scifact.py scifact.zip --base-model ./bert-base-uncased --seed 2026 --out runs/s2026
```

Each directory contains the BM25 and model runs, mined pairs, checkpoints
and reports at cutoffs 1 and 10. Inspect `runs/s42/adaptive-top1/index.html`.
Only the original CPU model and the seed-42 student are needed for the
distillation comparison. Skip `--distill` on the remaining runs.

### Protocol

- 5,183 documents (title + line break + body), 809 official training queries
  and 300 test queries. Shared corpus, disjoint query IDs. This is supervised
  in-domain fine-tuning. No claims of zero-shot or cross-domain performance.
- One training triple per query. The first high-ranked unjudged BM25 result
  is used as a **weak negative**, skipping duplicate positive text.
  BEIR does not label every relevant document. The script explicitly opts
  into this risk. The general-purpose CLI requires explicit zeros by default.
- BERT base uncased, newly initialized binary classifier, pairwise logistic
  loss on logit differences, full fine-tuning, 1 epoch, AdamW learning rate
  2e-5, batch of 4 triples, max length 128, gradient norm cap 1.
  Seeds affect initialization, dropout and shuffling. No checkpoint selection.
- Python 3.13, torch 2.12.0+cu132, transformers 4.57.6. Model weights SHA-256
  `68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3`.
  A different checkpoint revision or kernel can change results. The reported
  seed-42 selective run used a reloaded checkpoint. Timings are illustrative.
- The linear baseline uses 20 epochs and seed 42. Distillation uses teacher
  weight 0.5 and temperature 2.0. See [training details](training.md).

## Replay other budgets on a validation set

```sh
ranklens-lab sweep --queries runs/s42/queries.jsonl --baseline runs/s42/bm25.jsonl --scored runs/s42/bert.jsonl --depths 5 10 --margins 5 --output runs/s42/policies.jsonl
```

This example reproduces the test-set table. For model selection, substitute
validation files. Each depth includes an ungated control. A full reference
ranking must have one comparable score per document, and all candidate IDs
must match the baseline. The replay assumes independent query-document scores.
It counts pairs and ignores replay time. Measure a chosen policy separately
with `ranklens-lab rerank --depth 5 --margin 5`. Score ranges depend on the
retriever. A threshold for BM25 is meaningless on an RRF or cosine scale.
