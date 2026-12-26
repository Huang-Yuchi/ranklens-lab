# Compare two TREC runs

Use the standalone converter from the repository root. It uses only the Python
standard library. Install RankLens Lab to run the comparison.

```sh
python scripts/import_trec.py --qrels qrels.txt --baseline old.run --candidate new.run --queries topics.tsv --out runs/trec
ranklens-lab compare --queries runs/trec/queries.jsonl --baseline runs/trec/baseline.jsonl --candidate runs/trec/candidate.jsonl -k 10 --out runs/trec-report
```

The converter creates a **new directory** with three JSONL files. Existing
directories are refused. Open `runs/trec-report/index.html` to inspect results.
To see passages, add `--corpus corpus.jsonl` to the comparison command. The
corpus should contain one object per line such as
`{"id":"d12","text":"A passage from the index."}` and cover all referenced IDs.

## Input files

Use headerless UTF-8 text. Blank lines are skipped. IDs retain leading zeros.

**Judgments** use four whitespace-separated fields per line.

```text
001 0 d12 3
001 0 d14 0
```

The fields are query ID, iteration, document ID and integer grade. Each pair
can appear once. Grades must be 0–3. Resolve negative or special labels
explicitly before importing. A query without positive grades is excluded
from relevance averages. Interpret its false return rate only if it actually
has no answer.

**Runs** use six whitespace-separated fields. Supply one run tag per file.

```text
001 Q0 d14 1 0.95 old
001 Q0 d12 2 0.75 old
```

The fields are query ID, placeholder, document ID, rank, score and run tag.
The importer trusts explicit **rank** even if scores disagree. Ranks must be
unique and contiguous starting at 1 for each query. Documents may not repeat
within a query. Scores must be finite and are discarded. If the original
system orders by score or uses placeholder ranks, generate explicit ranks
before conversion. This convention can produce different results from
evaluators that sort by score.

**Query text** is optional. Give `--queries` a TSV file with one query ID and
its text separated by a literal tab. Include every judged ID exactly once.
Additional topics are ignored. Without this file, the converter uses the ID
as display text. Provide real queries before mining or training.

## Missing results

Judgments define the query set. An unknown query ID in either run fails the
import. An absent query also fails by default. Use `--allow-missing` only when
the system genuinely returned nothing. The converter then emits an explicit
empty ranking for each absent query and prints insertion counts by run.
An empty result on an answerable query scores zero. This option can bias the
comparison if a run was truncated during export.
