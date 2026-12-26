# Contributing

Bug reports with a small synthetic query and two ranked lists are especially
helpful. Remove credentials, private text and usernames. Generated reports
include the reviewed data.

## Local checks

Use Python 3.10 or newer in a fresh virtual environment. From the checkout, run

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
ruff format --check .
ranklens-lab demo --out runs/demo
python examples/workflow.py
python examples/route.py
python examples/audit.py
python examples/streaming.py
```

For the optional offline model tests, install `.[neural,dense]`. For the browser
tests, install `playwright` and run `python -m playwright install chromium`.
Alternatively add `--channel chrome` to each check to use an installed Chrome.
Use `--screenshots` on the corresponding check when updating preview images.

```sh
python scripts/check_ui.py
python scripts/check_lab.py
python scripts/check_viewer.py
python scripts/check_results.py
```

Edit the viewer sources in `src/ranklens_lab/assets/viewer.*`. Rebuild the
standalone public page and the dashboard data snapshot before running tests.

```sh
python -c "from ranklens_lab.report import render_viewer; from ranklens_lab.data import write_text; write_text('docs/viewer.html', render_viewer(site=True))"
python scripts/results.py
```

Refresh `docs/index.html` by copying the default `runs/demo/index.html` file.
Only publish the synthetic fixture on the review page. Never copy a report
from a real user. The budget study has a separate [reproduction guide](docs/study.md).
Its public files contain aggregates and per-query metrics without any query
text, document text, original identifiers or checkpoints.
The [transfer experiment](docs/transfer.md) records its own data and stopping
rules. Keep target scores out of action selection and retain short batches.

Keep the base package free from runtime dependencies. Put model imports inside
optional backends. Verify ties, short lists, unjudged documents and empty runs
when changing retrieval logic. Document changes to the evaluation population.

## Distribution checks

Build from a clean checkout with `python -m build`, then run
`python -m twine check --strict dist/*`. Test the wheel in a fresh environment
outside the checkout, including `ranklens-lab demo` and the HTML report. Verify
that the wheel and source archive contain no experiment data, generated user
reports or checkpoints. Publishing is a separate maintainer action.
