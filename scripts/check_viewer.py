"""Exercise the local report viewer without a server. Compare its scores with Python."""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from ranklens_lab import compare

DOCS = Path(__file__).resolve().parents[1] / "docs"


def measure(rows, k):
    return compare(
        [{key: r[key] for key in ("id", "query", "qrels")} for r in rows],
        [{"id": r["id"], "ranking": r["baseline"]} for r in rows],
        [{"id": r["id"], "ranking": r["candidate"]} for r in rows],
        k=k,
        samples=0,
    )


def cutoffs(page, rows):
    for k in [1, 2, 3, 1]:
        py = measure(rows, k)
        page.locator("#cutoff").select_option(str(k))
        for metric, expected in py["delta"].items():
            if metric == "false_return_rate":
                continue
            page.locator(f'button[data-metric="{metric}"]').click()
            actual = float(page.locator("#delta").inner_text())
            assert math.isclose(actual, expected, abs_tol=0.000051)
            values = [float(x) for x in page.locator("#bars strong").all_text_contents()]
            assert math.isclose(sum(values), expected, abs_tol=0.00016)
        for status, count in py["counts"].items():
            expect(page.locator(f"#filters [data-status={status}] b")).to_have_text(str(count))
        assert ("95%" in page.locator("#ci").inner_text()) == (k == 1)
    page.locator('[data-metric="ndcg"]').click()


def download(page, expected_ids):
    with TemporaryDirectory() as tmp, page.expect_download() as event:
        page.locator("#export").click()
        path = Path(tmp) / event.value.suggested_filename
        event.value.save_as(path)
        assert json.loads(path.read_text(encoding="utf-8")) == expected_ids


def load(page, report):
    data = json.dumps(report).encode("utf-8") if isinstance(report, dict) else report
    page.locator("#file").set_input_files(
        {"name": "report.json", "mimeType": "application/json", "buffer": data}
    )


def uploads(page, sample):
    # Literal markup and JS property names are valid text and must stay inert.
    markup = '<img src="https://invalid.example/pixel" onerror="alert(1)">'
    rows = [
        dict(
            id="private-qid",
            query=markup,
            qrels={"__proto__": 2, "constructor": 0},
            baseline=["__proto__", "constructor", "toString"],
            candidate=["constructor", "toString", "__proto__"],
        )
    ]
    report = measure(rows, 2)
    load(page, report)
    expect(page.locator("#source")).to_have_text("Local file")
    expect(page.locator("#detail h2")).to_have_text(markup)
    assert not page.locator("img").count()
    assert "private-qid" not in page.url
    assert page.locator(".trace .relevant").count() == 2
    expect(page.locator("#delta")).to_have_text("-1.0000")
    download(page, ["private-qid"])

    wrong_score = deepcopy(report)
    wrong_score["rows"][0]["after"]["ndcg"] = 0.5
    duplicate = deepcopy(report)
    duplicate["rows"].append(duplicate["rows"][0])
    for broken in (wrong_score, duplicate, b"not JSON", b'{"id":"\xff"}', dict(schema_version=3)):
        load(page, broken)
        expect(page.locator("#error")).to_be_visible()
        expect(page.locator("#detail h2")).to_have_text(markup)
        load(page, report)
        expect(page.locator("#error")).to_be_hidden()

    # A valid report without a single positive should show no effect estimate.
    load(page, measure([sample["rows"][-1]], 1))
    expect(page.locator("#delta")).to_have_text("—")
    expect(page.locator("#detail .meta bdi")).to_have_text("unknown")
    page.locator("#reset").click()
    expect(page.locator("#source")).to_have_text("Demo data")
    transfer = page.evaluate_handle(
        """value => {
          const data = new DataTransfer();
          data.items.add(new File([value], 'report.json'));
          return data;
        }""",
        json.dumps(report),
    )
    page.dispatch_event("body", "drop", {"dataTransfer": transfer})
    expect(page.locator("#detail .meta bdi")).to_have_text("private-qid")
    page.locator("#reset").click()


def check(page, screenshots):
    page.goto((DOCS / "viewer.html").as_uri() + "?lang=zh")
    expect(page.locator("#detail .meta bdi")).to_have_text("lr")
    sample = json.loads(page.locator("#fixture").text_content())
    # Keep the viewer in sync with the CLI fixture tested in tests/test_docs.py.
    raw = (DOCS / "index.html").read_text(encoding="utf-8")
    reference = raw.split('id="ranklens-data" type="application/json">', 1)[1].split("</script>", 1)
    assert sample["rows"] == json.loads(reference[0])["report"]["rows"]
    if screenshots:
        page.screenshot(path=DOCS / "viewer-zh.png", full_page=True)
    page.locator("#lang").click()
    if screenshots:
        page.mouse.move(0, 0)
        page.screenshot(path=DOCS / "viewer.png", full_page=True)
    cutoffs(page, sample["rows"])
    page.locator("#bars [data-status=lost]").click()
    download(page, ["lr", "cache"])
    page.locator("#results .query").last.press("Enter")
    expect(page.locator("#detail .meta bdi")).to_have_text("cache")
    assert "irrelevant" in page.locator("#detail .note").inner_text()
    page.locator("#find").fill("LR-ALT")
    download(page, ["lr"])
    page.locator("#find").fill("does not occur")
    expect(page.locator("#export")).to_be_disabled()
    expect(page.locator("#detail .empty")).to_be_visible()
    page.locator("#find").clear()
    page.locator("#filters [data-status=all]").click()
    page.locator("#sort").select_option("file")
    page.locator("#next").click()
    expect(page.locator("#detail .meta bdi")).to_have_text(sample["rows"][5]["id"])
    download(page, [r["id"] for r in sample["rows"]])
    page.locator("#prev").click()
    uploads(page, sample)
    for width in (320, 375, 530, 768, 801, 950, 1100, 1280):
        page.set_viewport_size({"width": width, "height": 820})
        for _ in range(2):
            page.locator("#lang").click()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), width
            assert page.locator(".trace path").count() == 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="System browser, e.g. chrome")
    parser.add_argument("--screenshots", action="store_true", help="Update the Chinese preview")
    args = parser.parse_args()
    errors = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel=args.channel)
        page = browser.new_page(
            viewport={"width": 1370, "height": 960},
            device_scale_factor=1.5 if args.screenshots else 1,
        )
        page.set_default_timeout(6000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") else None)
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        check(page, args.screenshots)
        browser.close()
    if errors:
        raise RuntimeError(errors)
    print("RankLens viewer passed offline checks for cutoffs, file import, filtering and export")


if __name__ == "__main__":
    main()
