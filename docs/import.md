# Replay an existing study

The optional [import script](../scripts/import_project.py) converts two specific
local data layouts. It uses the Python standard library and reads saved files
without running the source projects. No model, private log or dataset is bundled.
Run these commands from a repository checkout. Substitute the directory that
contains your source files and use a new or empty output folder for each import.

## Quora question pairs

```sh
python scripts/import_project.py quora --project /path/to/final-project --out runs/quora
```

This adapter expects a minBERT retrieval study with all three files below.
The original course data by itself does not include the saved rankings.

* `data/quora-dev.csv` and `data/quora-train.csv` are tab-separated, with
  `sentence1`, `sentence2` and `is_duplicate` columns.
* `results/upgrade/ranking/quora.jsonl` has one row per query with `query`,
  `corpus_size` and three arrays of zero-based document numbers
  (`original`, `after` and `gold`).

Document numbers follow the first appearance of each distinct second question
in the development file after trimming and lowercasing both questions. The
original study excludes empty questions and pairs containing U+3400–U+9FFF.
Use the exact original file order. The script checks the corpus size,
development positives and candidate membership, but cannot detect all possible
reorderings with those checks alone.

The baseline preserves the original retrieval order. The candidate preserves
the reranked order. A training pair marked as a duplicate in either direction
can suggest a missing development judgment. Such pairs go into `hints.jsonl`
only. They never add points. A hint does not establish model exposure, an
incorrect label or a better answer. Audit these cases independently and do not
use this development replay to claim held-out gains.

## LabPilot knowledge retrieval

```sh
python scripts/import_project.py labpilot --project /path/to/AgentProject --out runs/labpilot
```

This adapter reads `data/knowledge/*.md` with a unique `Doc-ID:` header in the
first 20 lines. It pairs the `bge` and `rrf` methods in
`artifacts/algorithms/dev_bge/retrieval.jsonl` by exact `query`, using
`expected` as the relevant document ID. It rejects conflicting repeats and
unmatched queries. Each saved `top5` list is deduplicated in first-seen order
because several chunks can come from the same document. Shorter lists remain
short. The result is a document-level comparison on the original questions.
It does not run an encoder, translate text, or infer chunk-level relevance.
There are no external hints in this format.

## Compare the converted runs

Each import writes five UTF-8 JSON Lines files. For the LabPilot replay replace
`runs/quora` with `runs/labpilot` throughout.

```sh
ranklens-lab compare --queries runs/quora/queries.jsonl --corpus runs/quora/corpus.jsonl --baseline runs/quora/baseline.jsonl --candidate runs/quora/candidate.jsonl --hints runs/quora/hints.jsonl --k 1 --out runs/quora-report
```

Both adapters export positive judgments only. Unjudged documents stay unknown.
Review negatives explicitly before mining training pairs. Keep exported files
and reports private unless you have permission to share the underlying data.
