# Inspect a regression and review the evidence

Use the offline report when two systems disagree. Start with the actual query and
the returned passages. A score change on its own cannot tell you whether a new
answer is wrong or simply missing from your judgments.

## Generate the report

Run this command in the directory containing your input files.

```sh
ranklens-lab compare --queries queries.jsonl --baseline before.jsonl --candidate after.jsonl --corpus corpus.jsonl --out report
```

Open `report/index.html` in a recent browser with JavaScript enabled. The report
works offline. Pass a corpus to include passage text. Without it, reviewers will
only see document IDs. The language switch supports English and Chinese.

**Keep the file private when the data is private.** It embeds queries, returned
text, document IDs and original judgments. No server or API key is required.

## Find out what changed

1. Select **Lost** to find queries where the baseline returned a labeled positive
   in the first *k* results and the candidate did not.
2. Narrow the diagnostics filter. **Below cutoff** means a labeled positive
   appears lower in the candidate ranking. **Missing from pool** means none
   appears anywhere in the saved candidate ranking. Check the original depth
   before attributing a failure to the retriever.
3. Inspect **Unjudged top result**. An unjudged document and an explicitly
   irrelevant document both receive zero gain in the metrics, but only the
   latter has a confirmed grade of zero.

The table compares candidate scores against baseline scores. Positive quality
changes and lower costs are shown in green. When available, the 95% interval
describes the paired change. An interval that spans zero warrants caution.
Queries without a positive label are excluded from relevance averages. Interpret
their false return rate only when the lack of a valid answer is verified.

## Run a blind pass

Open the report directly with `#review` appended to its address to start blind.
For example, open `index.html?lang=zh#review` to start in Chinese. Reviewers should
avoid reading the comparison first. Blind mode hides original labels, ranks and
system names in the interface. Anyone with the file can still inspect the data.

For each query, the workspace combines both rankings, removes duplicate document
IDs and shuffles the pool. Read each passage independently. Use this rubric or
define a domain-specific one before reviewing.

| Grade | Suggested interpretation |
| --- | --- |
| 0 | Irrelevant, contradicts a constraint, or answers another question |
| 1 | Partially relevant and provides some supporting information |
| 2 | Useful evidence that addresses most of the question |
| 3 | Direct answer that respects all stated constraints |

All positive grades count as a hit. A passage that merely contains related
keywords should get zero. Leave uncertain cases ungraded or use **Clear**.
Select **Reveal ranks & labels** to inspect the original evidence after scoring.

## Save, resume and adjudicate

Select **Export grades** before closing or refreshing. The browser keeps changes
in memory only. The JSONL file contains one decision per query and document.

```json
{"id":"lr","doc_id":"lr-alt","grade":2}
```

Use **Import grades** with the same report to resume. Each pair must belong to
the displayed rankings. A duplicate pair in the file, a conflict with a local
decision or an invalid grade rejects the entire import. Keep separate reviewers'
exports until disagreements have been resolved.

The report never silently edits the source judgments or recalculates outcomes.
After adjudication, create a separate query file and rerun both systems against
it. For example, use the Python API in a directory containing the input files.

```python
from ranklens_lab import apply_reviews, load_corpus, read_jsonl, write_jsonl

updated = apply_reviews(
    read_jsonl("queries.jsonl"),
    load_corpus("corpus.jsonl"),
    read_jsonl("ranklens-grades.jsonl"),
)
write_jsonl("reviewed-queries.jsonl", updated)
```

Conflicting original grades raise an error by default. Use `replace=True` only
after adjudication. Keep the original report and record the label version.
Do not train on judgments from your held-out evaluation set.
