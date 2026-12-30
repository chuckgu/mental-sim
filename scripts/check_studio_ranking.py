"""Check an offline results page created by ./studio rank with trusted inputs."""

import argparse
import csv
import io
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(page, path, folder, axe):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: errors.append(r.url)
        if r.url.startswith(("http:", "https:"))
        else None,
    )
    if axe:
        page.add_init_script(script=axe.read_text())
    page.goto(path.resolve().as_uri())
    get = page.locator
    result = json.loads(get("#payload").text_content())
    n = len(result["standings"])
    count = len(result["protocol"]["trials"])
    assert get("#leaders tbody tr").count() == n
    assert get("#trials tbody tr").count() == count
    assert n >= 2

    def capture(w, h, title):
        page.set_viewport_size({"width": w, "height": h})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        if folder:
            page.screenshot(path=folder / (title + ".png"), full_page=True)
        if axe:
            findings = page.evaluate(
                """async()=> (await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}})).violations.map(v=>[v.id,v.nodes[0].target,v.nodes[0].failureSummary])"""
            )
            assert not findings, findings
        assert not errors, errors

    capture(1480, 950, "standings")
    get(".policy").last.click()
    r = result["standings"][-1]
    assert get("#name").inner_text() == r["agent"]
    get("#condition").select_option("miss")
    expected = [t for t in result["trials"] if t["id"] == r["id"] and not t["success"]]
    if expected:
        with page.expect_download() as dl:
            get("#trialsCSV").click()
        data = dl.value.path().read_bytes().decode("utf-8-sig")
        assert len(list(csv.DictReader(io.StringIO(data)))) == len(expected)
    get("#language").click()
    assert get("html").get_attribute("lang") == "en"
    get("#case").select_option(result["trials"][0]["case"])
    get("#source").select_option("ref")
    get("#search").fill("rig_goal")
    assert get(".policy").count() == 1
    capture(390, 844, "mobile")
    get("#search").fill("")
    capture(1280, 720, "review")
    with page.expect_download() as dl:
        get("#json").click()
    assert json.loads(dl.value.path().read_text()) == result
    assert not errors, errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("html", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--axe", type=Path)
    args = p.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(offline=True)
        page.set_default_timeout(8000)
        check(page, args.html, args.out, args.axe)
        browser.close()
    print("OK offline leaderboard, languages, filters and downloads")


if __name__ == "__main__":
    main()
