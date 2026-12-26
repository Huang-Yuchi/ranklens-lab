# Train a reranker

A reranker only changes the order of documents your retriever already found.
Check candidate recall before spending time on training. If the evidence is
missing, first improve indexing or retrieval.

## Prepare training pairs

Use a **training split** for mining. For each query, the miner selects a judged
relevant document and a high-ranking distractor. By default it uses explicit
zero grades as negatives. An unjudged document can still be a good answer.
Review those cases before treating them as negatives.

Both trainers read JSON Lines. Each line must have three nonempty text fields.
Keep the IDs and mining metadata to trace training examples back to judgments.

```json
{"id":"q1","query":"Install CUDA 12.1","positive_id":"d1","positive":"CUDA 12.1 installation guide","negative_id":"d2","negative":"CUDA 11.8 installation guide"}
```

Group paraphrases, duplicate documents and related versions before splitting.
Keep a separate validation set for choosing the training budget, checkpoint
and reranking depth. Reserve an untouched test set for final reporting.
Never tune against your release gate.

## Start with the CPU baseline

From a directory containing `pairs.jsonl`, a corpus and a held-out run:

```sh
ranklens-lab train --pairs pairs.jsonl --output model.json --epochs 20 --seed 42
ranklens-lab rerank --model model.json --corpus corpus.jsonl --queries queries.jsonl --run run.jsonl --output reranked.jsonl --depth 10
```

The default model is a linear ranker. Open `model.json` to inspect nine learned
weights. Features measure term coverage, Jaccard overlap, word bigrams,
character trigrams, query containment, number coverage, missing numbers,
negation mismatch and relative text length. Adjacent Chinese characters form
useful bigrams without a segmentation library. Negation detection is a simple
English and Chinese heuristic. The model cannot reliably infer paraphrases
or determine which words a negation modifies.

The optimizer uses seeded, shuffled SGD with L2 regularization. It minimizes
`softplus(negative_score - positive_score)`. The command replaces the named
JSON file. Use distinct paths for experiments. The reported initial and final
losses measure hard-label pairwise loss on the training data. Ties count as
incorrect in training pair accuracy. Use a held-out retrieval comparison to
measure generalization.

## Fine-tune a Transformer

Install the optional dependencies in a separate environment. From the
repository root, run:

```sh
python -m pip install ".[neural]"
```

Point `--base-model` at a local Hugging Face encoder directory with tokenizer,
configuration and safetensors weights. You can also pass a Hub ID if you
intend to download the model. Choose a checkpoint trained on the languages
in your collection. A bare encoder initializes a new classification head.
An existing sequence classifier must have one output logit or two logits
with label 1 meaning relevant. Custom remote code is disabled.

```sh
ranklens-lab train --pairs pairs.jsonl --base-model ./encoder --output student --epochs 1 --batch-size 2 --max-length 128 --device auto
ranklens-lab rerank --model student --corpus corpus.jsonl --queries queries.jsonl --run run.jsonl --output neural.jsonl --depth 10 --device auto
```

The output directory must be empty or new. It stores the model, tokenizer and
maximum input length. The default device is CUDA when available, otherwise CPU.
The trainer updates **all** model parameters with AdamW. One batch of two
triples produces four query-document inputs. Each input uses the joint token
budget including special tokens. Longest-first truncation may remove evidence
at the end of a document. If memory is tight, start with one triple per batch
and a shorter maximum sequence length. Check that the relevant text survives.

Scores are uncalibrated. A binary head uses the difference between logits for
labels 1 and 0. Training reports example-weighted mean losses during the first
and last epochs. The two values coincide in a one-epoch run. Seeds make the
ordering repeatable, but hardware and kernels may affect floating-point results.

## Distill a teacher into a small model

The Python API accepts any callable returning one finite relevance score per
input pair, in order. Use a trained teacher and the training split only.

```python
from pathlib import Path

from ranklens_lab import learning, neural, read_jsonl

pairs = read_jsonl(Path("pairs.jsonl"))
teacher = neural.load_scorer(Path("teacher"), device="cpu", batch_size=8)
stats = learning.train(
    pairs,
    Path("distilled.json"),
    teacher=teacher,
    teacher_weight=0.5,
    temperature=2.0,
)
score = learning.load_scorer(Path("distilled.json"))
print(stats)
print(score([("CUDA 12.1", "CUDA 11.8 guide"), ("CUDA 12.1", "CUDA 12.1 guide")]))
```

For a Transformer student, use `neural.train(pairs, Path("student"), base_model=Path("encoder"), teacher=teacher)`.
The teacher scores each training pair once before optimization. The student
learns both the annotated preference and the teacher's relative confidence.
The soft target is the sigmoid of the teacher's score difference divided by
temperature. The distillation loss is binary cross entropy on the student's
temperature-scaled margin, multiplied by temperature squared. A teacher
weight of zero disables distillation and a weight of one uses only soft labels.

To evaluate distillation, fit a student with and without the teacher using
the same initialization, data order and budget. Measure quality on identical
candidates and latency on the same hardware. A smaller student can reduce
inference cost. Distillation alone does not change the size of a fixed model.
