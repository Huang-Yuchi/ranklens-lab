"""Smoke-test the static budget explorer from disk without contacting any server."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"


def capture(page, filename):
    """End the preview below the workbench, before the first comparison row."""
    panel = page.locator(".workbench").bounding_box()
    page.screenshot(
        path=DOCS / filename,
        clip={
            "x": 0,
            "y": 0,
            "width": page.viewport_size["width"],
            "height": math.ceil(panel["y"] + panel["height"] + 20),
        },
    )


def check_export(page, dataset):
    with TemporaryDirectory() as tmp, page.expect_download() as event:
        page.locator("#export").click()
        path = Path(tmp) / "study.csv"
        event.value.save_as(path)
        with path.open(encoding="utf-8", newline="") as handle:
            entries = list(csv.DictReader(handle))
    assert len(entries) == len(dataset["points"])
    for row, point in zip(entries, dataset["points"], strict=True):
        assert row["dataset"] == dataset["id"] and row["policy"] == point["policy"]
        assert int(row["budget_pairs"]) == point["budget"]
        assert int(row["scored_pairs"]) == point["pairs"]
        assert math.isclose(float(row["ndcg@10"]), point["ndcg"])
        for depth in range(11):
            assert int(row[f"count_depth_{depth}"]) == point["depths"].get(str(depth), 0)


def check_lab(page, screenshots):
    content = (DOCS / "lab-data.js").read_text(encoding="utf-8")
    study = json.loads(content.strip().removeprefix("window.RANKLENS_STUDY = ").removesuffix(";"))
    url = (DOCS / "lab.html").as_uri()
    page.goto(url + "?lang=en")
    assert page.locator("#error").is_hidden()
    assert page.locator("#dataset").input_value() == "scifact"
    assert page.locator("#budget").input_value() == "3"
    assert page.locator("#comparison tr").count() == 6
    if screenshots:
        capture(page, "lab.png")
    page.locator("#language").click()
    assert page.locator("html").get_attribute("lang") == "zh"
    assert page.locator("nav .viewer-link").get_attribute("href") == "./viewer.html?lang=zh"
    if screenshots:
        page.mouse.move(0, 0)
        capture(page, "lab-zh.png")
    page.locator("#language").click()
    slider = page.locator("#budget")
    for dataset in study["datasets"]:
        page.locator("#dataset").select_option(dataset["id"])
        assert page.locator("#dataset").input_value() == dataset["id"]
        page.locator("#legend [data-policy=learned]").click()
        slider.press("Home")
        for limit in range(11):
            if limit:
                slider.press("ArrowRight")
            assert int(slider.input_value()) == limit
            chosen = next(
                p
                for p in dataset["points"]
                if p["policy"] == "learned" and p["budget"] == limit * dataset["test"]
            )
            value = float(page.locator("#score").inner_text())
            assert math.isclose(value, chosen["ndcg"], abs_tol=0.000051)
            spent = int(page.locator("#spent").inner_text().split("/")[0].replace(",", ""))
            assert spent == chosen["pairs"] <= chosen["budget"]
            assert page.locator("#comparison tr.chosen").count() == 1
        check_export(page, dataset)

    page.locator("#legend [data-policy=gap]").press("Enter")
    page.locator("[data-metric=hit1]").click()
    assert page.locator("#score").inner_text().endswith("%")
    slider.press("ArrowLeft")
    assert slider.input_value() == "9"
    page.locator("#comparison button[data-policy=fixed]").click()
    page.locator("#share").click()
    field = page.locator("#share-url")
    link = field.input_value()
    assert urlsplit(link).scheme == "https"
    assert parse_qs(urlsplit(link).query)["policy"] == ["fixed"]
    page.locator("#graph").click(position={"x": 55, "y": 45})
    assert slider.input_value() == "0"
    page.locator("#pairs-analysis summary").click()
    page.locator("#control").select_option("gap")
    assert "95% CI" in page.locator("#contrast").inner_text()
    page.goto(url + "?lang=zh&dataset=nfcorpus&budget=6&metric=mrr&policy=gap")
    assert page.locator("#dataset").input_value() == "nfcorpus"
    assert slider.input_value() == "6"
    assert page.locator("#metric-name").inner_text() == "MRR@10"
    assert page.locator("#legend [data-policy=gap]").get_attribute("aria-pressed") == "true"
    for width in (320, 375, 560, 768, 900, 965):
        page.set_viewport_size({"width": width, "height": 820})
        for _ in range(2):
            page.locator("#language").click()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert page.locator("#chart path").count() >= 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Use a system browser, e.g. chrome")
    parser.add_argument("--screenshots", action="store_true", help="Refresh README images")
    args = parser.parse_args()
    errors = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel=args.channel)
        page = browser.new_page(
            viewport={"width": 1370, "height": 885},
            device_scale_factor=1.5 if args.screenshots else 1,
        )
        page.set_default_timeout(6000)
        # Exercise the manual fallback without altering a developer's clipboard.
        page.add_init_script("Object.defineProperty(navigator, 'clipboard', {value: undefined})")
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "request", lambda req: errors.append(req.url) if req.url.startswith("http") else None
        )
        check_lab(page, args.screenshots)
        browser.close()
    if errors:
        raise RuntimeError(errors)
    print("Budget explorer passed offline checks for data, controls, export, links and layout")


if __name__ == "__main__":
    main()
