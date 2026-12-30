"""Play the synthetic lamina in the Studio UI. Requires Playwright/Chromium."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from playwright.sync_api import sync_playwright

from scripts.check_studio import running


def check(browser, port, folder=None):
    base = f"http://127.0.0.1:{port}/"
    p = browser.new_page(viewport={"width": 1500, "height": 960}, accept_downloads=True)
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on(
        "response",
        lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None,
    )
    p.set_default_timeout(150_000)
    get = p.locator

    def capture(name):
        if folder:
            p.wait_for_timeout(120)
            p.screenshot(path=folder / (name + ".png"), full_page=True)

    def wait_run(name="sweep"):
        get(f'body[aria-busy="false"] #sim[data-preset="{name}"]').wait_for()
        assert not get("#lost").is_visible()
        assert not get("#problem").is_visible()

    def seek(i):
        get("#timeline").evaluate(
            "(el,i)=>{el.value=i;el.dispatchEvent(new Event('change'))}", i
        )
        get(f'#sim[data-tick="{i}"]').wait_for(timeout=12000)

    p.goto(base + "?lab=milling")
    wait_run()
    assert get("#timeline").get_attribute("max") == "159"
    assert int(get("#gl").get_attribute("data-grains")) > 0
    assert get("#scope").get_attribute("src").startswith("data:image/jpeg")
    capture("lamina")
    p.click("#start")
    get('#sim[data-tick="0"]').wait_for()
    assert get("#gl").get_attribute("data-grains") == "0"
    assert "5.00 N" in get("#along").inner_text()
    first = get("#section").get_attribute("src")
    p.click("#play")
    p.wait_for_function("()=>+document.querySelector('#sim').dataset.tick>=5")
    p.click("#play")
    assert int(get("#sim").get_attribute("data-tick")) >= 5
    p.click("#mechanics")
    assert get("#dialog table tr").count() > 1
    p.click("#closeModal")
    p.click("#cut")
    seek(10)
    assert "3.25 N" in get("#along").inner_text()
    seek(84)
    assert get("#gl").get_attribute("data-caps") == "on"
    assert first != get("#section").get_attribute("src")
    capture("cut")
    p.click("#scopeZoom")
    assert get("#largeImage").get_attribute("src") == get("#scope").get_attribute("src")
    p.click("#closeModal")
    p.click("[data-panel=events]")
    p.click("#jump")
    get('#sim[data-tick="158"]').wait_for()
    assert "15.716" in get("#eventList").inner_text()
    p.click("[data-layer='91']")
    p.click("[data-panel=score]")
    assert "0.0166" in get("#reportTable").inner_text()
    capture("through")
    with p.expect_download() as output:
        p.click("#export")
    with np.load(output.value.path(), allow_pickle=False) as data:
        s = json.loads(str(data["summary"]))
        assert s["complete"] and len(data["samples"]) == s["steps"]
        assert len(data["parcels"]) == s["parcels"] and s["parcels"] > 0
        assert len(data["frame_tick"]) == 160
    p.set_viewport_size({"width": 390, "height": 844})
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    capture("mobile")
    p.click("[data-layer='91']")
    for preset in ("forced", "locked", "narrow", "sweep"):
        get("#path").select_option(preset)
        wait_run(preset)
        if preset == "locked":
            assert get("#gl").get_attribute("data-grains") == "0"
        if preset in ("forced", "locked"):
            assert "15.716" not in get("#eventList").inner_text()
        capture(preset)
    p.click("#language")
    get("html[lang=en]").wait_for()
    wait_run()
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
    capture("english")
    assert p.evaluate("localStorage.getItem('drillbench.research.draft.1')===null")
    p.click("#new")
    get("#milling").wait_for()
    p.click("#milling")
    wait_run()
    assert not errors, errors
    p.close()
    print("M1 replay, emission markers, section, download and four presets passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    with running(args.port) as port, sync_playwright() as pw:
        b = pw.chromium.launch(
            args=[
                "--enable-unsafe-swiftshader",
                "--use-angle=swiftshader",
                "--use-gl=angle",
            ]
        )
        try:
            start = time.monotonic()
            check(b, port, args.out)
            print(f"Elapsed {time.monotonic() - start:.2f} s")
        finally:
            b.close()
