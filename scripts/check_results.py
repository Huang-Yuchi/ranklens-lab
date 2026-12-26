"""Exercise the bilingual results dashboard from disk with all measurements offline."""

import argparse
import json
import math
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"


def source(name):
    return json.loads((DOCS / f"{name}.json").read_text(encoding="utf-8"))


def check(page, screenshots):
    page.goto((DOCS / "results.html").as_uri() + "?lang=en")
    expect(page.locator("#error")).to_be_hidden()
    expect(page.locator("main")).to_be_visible()
    archive = page.evaluate("window.RANKLENS_RESULTS")
    for name in ("scaling", "streaming", "tokens", "transfer"):
        if name != "transfer" or (DOCS / "transfer.json").exists():
            assert archive[name] == source(name), (
                f"Rebuild results-data.js after changing {name}.json"
            )
    plans = [r for r in source("scaling")["results"] if r["name"] != "synthetic"]
    matching = sum(r["queries"] - r["exact"]["differing_choices"] for r in plans)
    total = sum(r["queries"] for r in plans)
    expect(page.locator("#matches")).to_have_text(f"{matching:,} / {total:,}")
    assert page.locator("#times .timing").count() == len(plans)
    assert page.locator("#times circle").count() == len(plans) * 10
    assert page.locator("#trials circle").count() == len(source("streaming")["trials"])
    expect(page.locator(".timing[aria-pressed=true]")).to_have_attribute("data-name", "fiqa")
    if screenshots:
        # Keep the above-the-fold comparison legible in the repository preview.
        pair = page.locator(".pair").bounding_box()
        clip = dict(
            x=0,
            y=0,
            width=page.viewport_size["width"],
            height=math.ceil(pair["y"] + pair["height"] + 16),
        )
        page.screenshot(path=DOCS / "results.png", clip=clip)
    page.locator("#lang").click()
    expect(page.locator("html")).to_have_attribute("lang", "zh")
    if screenshots:
        page.mouse.move(0, 0)
        pair = page.locator(".pair").bounding_box()
        clip["height"] = math.ceil(pair["y"] + pair["height"] + 16)
        page.screenshot(path=DOCS / "results-zh.png", clip=clip)
    for r in plans:
        page.locator(f".timing[data-name={r['name']}]").press("Enter")
        speed = r["exact"]["median_ms"] / r["bounded"]["median_ms"]
        expect(page.locator("#speed")).to_have_text(f"{speed:.1f}×")
    for record in source("tokens")["results"]:
        page.locator("#collection").select_option(record["dataset"])
        for name in ("pair_policy", "matched_pair_policy"):
            expect(page.locator("#token-note")).to_contain_text(f"{record[name]['pairs']:,}")
        rows = page.locator(".token-row")
        for i, key in enumerate(("fixed", "matched_pair_policy", "token_policy")):
            row = rows.nth(i)
            current = record[key]
            expect(row).to_contain_text(f"{current['tokens']:,}")
            expect(row).to_contain_text(f"{current['ndcg10']:.6f}")
            assert (
                int(row.locator("b").inner_text().replace(",", ""))
                == current["tokens"] - record["token_cap"]
            )
    for metric in ("p50", "p99", "p95"):
        page.locator(f"[data-metric={metric}]").click()
        values = [r["latency_ms"][metric] for r in source("streaming")["trials"] if r["pack"]]
        expect(page.locator("#tail")).to_contain_text(f"{max(values):.2f}")
    if (DOCS / "transfer.json").exists():
        expect(page.locator("#transfer")).to_be_visible()
        assert page.locator(".effect-row").count() == 4
        for i, result in enumerate(source("transfer")["datasets"].values()):
            for j, ref in enumerate(("fixed", "gap")):
                row = page.locator(".effect-row").nth(i * 2 + j)
                contrast = result["contrasts"][ref]
                delta = float(row.locator("b").last.inner_text())
                assert math.isclose(delta, contrast["delta"], abs_tol=0.000051)
                shown = row.locator("span").last.inner_text().strip("[]").split(", ")
                for value, expected in zip(shown, contrast["interval"], strict=True):
                    assert math.isclose(float(value), expected, abs_tol=0.000051)
    page.locator("#raw summary").click()
    assert page.locator("#observations table").count() == 2
    assert page.locator("#observations table").last.locator("tr").count() == 10
    for width in (320, 375, 390, 550, 768, 970, 984, 1165, 1366):
        page.set_viewport_size({"width": width, "height": 820})
        for _ in range(2):
            page.locator("#lang").click()
            lang = page.locator("html").get_attribute("lang")
            for name in ("comparison", "lab", "viewer", "index"):
                link = page.locator(f'[data-page="{name}"]').first.get_attribute("href")
                assert f"{name}.html?lang={lang}" in link
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (
                width,
                lang,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Use a locally installed browser, e.g. chrome")
    parser.add_argument("--screenshots", action="store_true", help="Update the two previews")
    args = parser.parse_args()
    errors = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel=args.channel)
        page = browser.new_page(
            viewport={"width": 1370, "height": 1050},
            device_scale_factor=1.5 if args.screenshots else 1,
        )
        page.set_default_timeout(5000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("request", lambda r: errors.append(r.url) if r.url.startswith("http") else None)
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        check(page, args.screenshots)
        browser.close()
    if errors:
        raise RuntimeError(errors)
    print("Results dashboard passed offline checks for measurements, controls, links and layout")


if __name__ == "__main__":
    main()
