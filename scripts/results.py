"""Snapshot public, aggregate-only benchmark data for the offline results page."""

import json
from pathlib import Path

from ranklens_lab.data import read_json, write_text

DOCS = Path(__file__).resolve().parents[1] / "docs"


def render():
    names = ("scaling", "tokens", "streaming", "transfer")
    tables = {name: read_json(DOCS / f"{name}.json") for name in names}
    return (
        "window.RANKLENS_RESULTS = "
        + json.dumps(tables, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )


if __name__ == "__main__":
    write_text(DOCS / "results-data.js", render())
