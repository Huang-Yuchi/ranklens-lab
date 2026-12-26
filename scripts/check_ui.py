"""Exercise the bundled UI with Playwright. Run after ranklens-lab demo."""

import argparse
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--channel", help="Use a system browser, e.g. chrome")
    cli.add_argument("--screenshots", action="store_true", help="Refresh README screenshots")
    cli.add_argument("--report", type=Path, default=Path("runs/demo/index.html"))
    args = cli.parse_args()
    url = args.report.resolve().as_uri()
    errors = []
    with sync_playwright() as driver, tempfile.TemporaryDirectory() as tmp:
        browser = driver.chromium.launch(channel=args.channel)
        page = browser.new_page(viewport={"width": 1280, "height": 960})
        page.set_default_timeout(7000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") else None)
        page.goto(url + "?lang=en")
        page.locator("#metrics tbody tr").first.wait_for()
        if args.screenshots:
            page.screenshot(path="docs/report.png")
        page.locator('[data-status="lost"]').click()
        assert page.locator("[data-query]").count() == 2
        page.locator("#language").click()
        assert page.locator("html").get_attribute("lang") == "zh"
        if args.screenshots:
            page.screenshot(path="docs/report-zh.png")
        page.goto(url + "?lang=zh#review")
        assert not page.locator("#overview").is_visible()
        page.locator('[data-grade="2"]').first.click()
        with page.expect_download() as download:
            page.locator("#export").click()
        path = Path(tmp) / "grades.jsonl"
        download.value.save_as(path)
        assert json.loads(path.read_text(encoding="utf8"))["grade"] == 2
        page.reload()
        page.locator("#import-file").set_input_files(path)
        page.locator("#feedback").wait_for()
        assert page.locator("#export").is_enabled()
        page.locator("#reveal").click()
        for width in (360, 768):
            page.set_viewport_size({"width": width, "height": 800})
            for tab in ("#compare-tab", "#review-tab"):
                page.locator(tab).click()
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        browser.close()
    if errors:
        raise RuntimeError(errors)
    print("Offline report passed: filters, locale, blind grades, round trip, responsive layout")


if __name__ == "__main__":
    main()
