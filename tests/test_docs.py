"""Keep the demo reproducible and ensure checkout instructions stay runnable."""

import json
import re
from pathlib import Path

from ranklens_lab.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_public_demo_is_authored_fixture_only(tmp_path):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    live = (tmp_path / "index.html").read_text(encoding="utf8")
    stored = (ROOT / "docs/index.html").read_text(encoding="utf8")

    # Very small floating-point differences can occur across Python versions.
    def split(page):
        prefix, data = page.split('id="ranklens-data" type="application/json">', 1)
        payload, tail = data.split("</script>", 1)
        parsed = json.loads(payload)
        return prefix, tail, parsed["corpus"], parsed["report"]["rows"]

    assert split(live) == split(stored)


def test_markdown_links():
    for document in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)\s]+)\)", document.read_text(encoding="utf8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (document.parent / link.split("#")[0]).resolve()
            if target.name == "ci.yml" and not (ROOT / ".github").exists():
                continue
            assert target.is_relative_to(ROOT) and target.is_file(), (document, link)


def test_quickstart_and_review_example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for line in (ROOT / "README.zh-CN.md").read_text(encoding="utf8").splitlines():
        if line.startswith("ranklens-lab ") and "runs/demo" in line:
            assert main(line.split()[1:]) == 0
    before, after = (
        json.loads(Path(f"runs/{key}/report.json").read_text(encoding="utf8"))
        for key in ("demo", "revised")
    )
    assert before["counts"]["lost"] == 2
    assert after["counts"]["lost"] == 1
