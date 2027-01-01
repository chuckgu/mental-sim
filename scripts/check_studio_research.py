"""End-to-end acceptance in Chromium using public CTs and a disposable catalogue.

Run with python -m scripts.check_studio_research after preparing all fixtures.
Install Playwright and its Chromium build in a development environment first.
"""

import argparse
import csv
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

from drillbench.studio.exchange import verify_bundle
from drillbench.studio.sdk import make_entry, example_policy, read_tape
from scripts.check_studio import running


def check(browser, port, folder=None, axe=None, theme="light"):
    base = f"http://127.0.0.1:{port}/"
    page = browser.new_page(
        viewport={"width": 1500, "height": 960}, accept_downloads=True
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "response",
        lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None,
    )
    if axe:
        page.add_init_script(script=axe.read_text())
    page.set_default_timeout(45000)
    page.add_init_script("window.print = () => { window.printReady = true }")
    page.goto(base + "spine")
    get = page.locator

    def until(js, seconds=50):
        # No eval / unsafe-eval in Studio's content security policy.
        stop = time.monotonic() + seconds
        while time.monotonic() < stop:
            if page.evaluate(js):
                return
            page.wait_for_timeout(75)
        raise AssertionError((js, errors, get("body").inner_text()[:750]))

    def wait_scene(tick=None, policy=None, path=None):
        until(
            "document.body.getAttribute('aria-busy')==='false' && document.querySelector('#sim')?.dataset.tick != null"
        )
        target = (
            "#sim"
            + ("" if tick is None else f'[data-tick="{tick}"]')
            + ("" if not policy else f'[data-policy="{policy}"]')
            + ("" if not path else f'[data-branch="{path}"]')
        )
        get(target).wait_for()
        until("""['scope','section'].every(k=>document.getElementById(k)?.naturalWidth)
            && document.getElementById('gl').clientHeight > 160""")
        assert not get("#lost").is_visible()
        assert not get("#problem").is_visible()

    def goto(name):
        get(f"#nav [data-page={name}]").click()
        get(f"#nav [data-page={name}][aria-pressed=true]").wait_for()

    def click(id):
        get("#" + id).click()

    def download(id, name=None):
        with page.expect_download() as job:
            click(id)
        b = job.value.path().read_bytes()
        if folder and name:
            (folder / name).write_bytes(b)
        return b

    def export(id, name=None):
        click("export")
        return download(id, name)

    def shot(name, audit=False):
        page.wait_for_timeout(230)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), name
        assert not errors, errors
        if audit and axe:
            violations = page.evaluate("""async ()=>(await axe.run(document,{runOnly:{type:'tag',
                values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}})).violations.map(v=>
                [v.id,v.nodes.slice(0,3).map(n=>n.target),v.nodes[0].failureSummary])""")
            assert not violations, (name, violations)
        if folder:
            page.screenshot(path=folder / (name + ".png"), full_page=True)

    def pdf(name):
        page.evaluate("window.printReady=false")
        click("export")
        click("print")
        until("window.printReady")
        body = page.pdf(format="A4", print_background=True, prefer_css_page_size=True)
        assert body[:4] == b"%PDF" and len(body) > 40_000
        if folder:
            (folder / name).write_bytes(body)
        page.evaluate("window.dispatchEvent(new Event('afterprint'))")

    def save(title):
        click("save")
        get("#projectName").fill(title)
        get("#notes").fill("local · public fixture only")
        click("saveRevision")
        get("dialog[open]").wait_for(state="hidden")

    def upload(name, body):
        get("#file").set_input_files(
            dict(
                name=name,
                buffer=body,
                mimeType="text/csv" if name.endswith(".csv") else "application/json",
            )
        )

    wait_scene(85, "rig_access", "A")
    assert get("html").get_attribute("data-theme") == "light"
    if theme == "dark":
        # The switch repaints in place and survives the reloads further down.
        light = page.evaluate("getComputedStyle(document.body).backgroundColor")
        click("theme")
        get("html[data-theme=dark]").wait_for()
        assert light != page.evaluate("getComputedStyle(document.body).backgroundColor")
        assert get("#sim").get_attribute("data-tick") == "85"
    print("Studio loaded", flush=True)
    shot("spine", True)
    # Playback locks the two camera views. Their pictures must not fade, the menu and
    # title must not blink, and a click on the menu must not be lost.
    click("play")
    until("document.getElementById('scopeZoom').disabled")
    faded = page.evaluate("""() => new Promise(done => {
        const parts = ['#scope', '#section', '#projectBar', ...document.querySelectorAll('[data-page]')];
        const faded = new Set(), stop = performance.now() + 1000;
        const strength = e => e ? getComputedStyle(e).opacity * strength(e.parentElement) : 1;
        (function look() {
            for (const p of parts)
                if (strength(p.nodeType ? p : document.querySelector(p)) < 1) faded.add(p.dataset?.page ?? p);
            performance.now() < stop ? requestAnimationFrame(look) : done([...faded]);
        })();
    })""")
    assert not faded, faded
    assert get("#scopeZoom").is_disabled(), "Playback ended too early"
    # Click as soon as a frame is requested, however fast the server answers it.
    page.evaluate("""() => new Promise(done => new MutationObserver((_, seen) => {
        if (document.body.getAttribute('aria-busy') !== 'true') return;
        seen.disconnect();
        document.querySelector('[data-page=library]').click();
        done();
    }).observe(document.body, {attributes: true, attributeFilter: ['aria-busy']}))""")
    get("#nav [data-page=library][aria-pressed=true]").wait_for()
    goto("sim")
    assert not get("#scopeZoom").is_disabled()
    click("jump")
    wait_scene(85)
    for selector in ["arm", "detail", "cut", "response", "interface"]:
        click(selector)
        shot(selector)
        if selector in ("cut", "response", "interface"):
            assert get("#gl").get_attribute("data-caps") == "on"
        if selector == "response":
            assert int(get("#gl").get_attribute("data-particles")) > 0
            assert float(get("#flowRate").inner_text()) > 0
    click("control")
    wait_scene(85, "rig_access", "A")
    until("document.getElementById('compare').value==='1'")
    shot("comparison")
    info = json.loads(export("resultJSON", "report.json"))
    assert len(info["scores"]) == 2
    assert info["traces"][0][85]["ligament_load"] > 0
    assert info["traces"][1][85]["cut"] == 0
    bundle = export("bundle", "frame.zip")
    assert verify_bundle(bundle)
    with ZipFile(io.BytesIO(bundle)) as z:
        assert json.loads(z.read("report.json"))["scores"] == info["scores"]
    pdf("report.pdf")
    click("scopeZoom")
    for name, depth in [("rgb", 8), ("depth", 16), ("tags", 8), ("section", 8)]:
        get(f"[data-channel={name}]").click()
        img = cv2.imdecode(
            np.frombuffer(download("imageFile"), dtype="u1"), cv2.IMREAD_UNCHANGED
        )
        assert img.dtype.itemsize * 8 == depth and img.max() > img.min()
        assert img.shape[:2] == ((640, 640) if name == "section" else (720, 720))
    page.keyboard.press("Escape")
    click("mechanics")
    click("toPlane")
    click("waveZoom")
    shot("audit", True)
    click("waveInspect")
    get("#instantImages img").first.wait_for()
    shot("instant", True)
    sample = json.loads(download("instantData", "instant.json"))
    assert sample["format"] == "drillbench.instant/1"
    assert abs(sample["time_s"] - sample["sample"] * 0.002) < 1e-9
    click("instantBack")
    get("#waveMetric").wait_for()
    rows = list(
        csv.DictReader(
            io.StringIO(download("waveCSV", "mechanics.csv").decode("utf-8-sig"))
        )
    )
    assert len(rows) == 5251
    click("waveJump")
    get("dialog[open]").wait_for(state="hidden")
    wait_scene()
    click("jump")
    wait_scene(85)
    click("spine")
    save("L4 first <check>")
    click("next")
    wait_scene(86)
    save("L4 second")
    goto("library")
    click("history0")
    click("history1")
    wait_scene(85)
    save("L4 restored")
    page.reload()
    wait_scene(85)
    goto("library")
    get("#items").get_by_text("v3", exact=True).wait_for()
    click("archive0")
    get("#openProject0").wait_for(state="detached")
    get('[data-arch="1"]').click()
    click("archive0")
    get("#archive0").wait_for(state="detached")
    get('[data-arch="0"]').click()
    click("openProject0")
    wait_scene(85)
    print("OK sensors, report, ZIP, 500 Hz and version recovery", flush=True)
    tape = export("commandsCSV", "commands.csv")
    assert read_tape(tape.decode("utf-8-sig")) == [
        row["request"] for row in info["traces"][0][1:]
    ]
    upload("commands.csv", tape)
    click("runCSV")
    wait_scene(policy="recorded")
    replay = json.loads(export("resultJSON"))
    assert replay["scores"][0] == info["scores"][0]
    save("L4 replay")
    click("fork")
    get("#action").select_option("lift")
    get("#count").select_option("5")
    click("runFork")
    wait_scene(path="B")
    branched = json.loads(export("downloadProject"))
    assert branched["index"] == 1 and len(branched["project"]["paths"]) == 2
    save("L4 branch")
    get("#path").select_option("0")
    wait_scene(path="A")
    click("intervene")
    click("checkRetraction")
    get("#openRetraction").wait_for()
    shot("retraction", True)
    for w in [320, 390, 1500]:
        page.set_viewport_size({"width": w, "height": 960 if w == 1500 else 804})
        page.wait_for_timeout(150)
        assert page.evaluate("""() => {
            const svg = document.querySelector('.retractPlot svg');
            const bounds = svg.viewBox.baseVal;
            const d = document.querySelector('dialog[open]');
            return d.scrollWidth <= d.clientWidth && [...svg.querySelectorAll('text')].every(n => {
              const b = n.getBBox();
              return b.x >= bounds.x && b.x + b.width <= bounds.x + bounds.width &&
                     b.y >= bounds.y && b.y + b.height <= bounds.y + bounds.height;
            });
        }"""), w
    audit = json.loads(download("saveRetraction", "intervention.json"))
    assert audit["report"]["outcome"] == "prevented"
    assert audit["report"]["decision"]["reasons"] == ["clearance"]
    assert audit["document"]["index"] == 2
    click("openRetraction")
    wait_scene(audit["report"]["decision"]["tick"], "recorded", "C")
    assert get("#compare").input_value() == "0"
    save("L4 retraction")
    goto("setup")
    click("preset-heat")
    click("create")
    wait_scene(87, "rig_heat")
    click("control")
    until("document.getElementById('compare').value==='1'")
    wait_scene(87, "rig_heat", "A")
    assert get("#metric").input_value() == "leak"
    assert int(get("#flowSeal").inner_text()) > 0
    assert get("#gl").get_attribute("data-flow") == "on"
    shot("heat", True)
    get("#path").select_option("1")
    wait_scene(87, "rig_heat", "B")
    assert int(get("#flowSeal").inner_text()) == 0
    shot("unheated")
    click("start")
    wait_scene(0)
    click("cut")
    get("#goalKey").wait_for()
    shot("target")
    save("L4 heat")
    # The previous editor must be removed before a slow catalogue resolves.
    pending = []

    def slow_cases(route):
        if route.request.post_data_json.get("op") == "cases":
            pending.append(route)
        else:
            route.continue_()

    page.route("**/api", slow_cases)
    goto("setup")
    until("document.querySelector('#editor')?.offsetWidth > 0")
    for _ in range(200):
        if pending:
            break
        page.wait_for_timeout(20)
    assert len(pending) == 1
    try:
        assert get("#rigFile").count() == 0, "Stale settings can consume an upload"
    finally:
        pending.pop().continue_()
        page.unroute("**/api", slow_cases)
    get("#rigFile").set_input_files("benchmarks/synthetic-fit.json")
    click("applyRig")
    get("#create:enabled").wait_for()
    rig = json.loads(download("saveRig"))
    assert rig["stiffness"] != 1
    click("preset-tilted")
    get("#create:enabled").wait_for()
    shot("rig", True)
    click("create")
    wait_scene(policy="rig_access")
    assert json.loads(export("downloadProject"))["project"]["rig"]["shape"] == "oval"
    save("L4 oval")
    print("OK CSV replay, branching, material fit, tilted rig", flush=True)
    goto("studies")
    click("batch")
    get('input[name=lag][value="1"]').uncheck()
    click("enqueue")
    click("transition")
    get("#transition.primary").wait_for()
    click("transition")
    get("#transition").wait_for(state="detached", timeout=90000)
    click("report")
    study = json.loads(download("studyJSON"))
    assert study["done"] == study["total"] == len(study["results"]) == 2
    assert all(r.get("score") for r in study["results"])
    goto("board")
    get("#ranking").wait_for()
    get("[data-track=precision]").click()
    get("[data-track=precision][aria-pressed=true]").wait_for()
    shot("leaderboard", True)
    click("review0")
    get("#trial23").wait_for()
    shot("study")
    click("trial2")
    wait_scene()
    click("mechanics")
    click("toPlane")
    shot("precision")
    page.keyboard.press("Escape")
    goto("board")
    entry = make_entry("quick", "sample-agent", example_policy)
    upload("entry.json", json.dumps(entry).encode())
    get("#studyTitle h1").wait_for()
    get("#trial3").wait_for(timeout=90000)
    get("#transition").wait_for(state="detached", timeout=90000)
    click("toRank")
    get("#ranking").get_by_text("sample-agent", exact=True).wait_for()
    assert "sample-agent" in download("rankingCSV").decode()
    print(
        "OK job cancellation, resumption, benchmark drilldown and submission",
        flush=True,
    )
    goto("sim")
    upload("shaft-005.json", Path("examples/research/shaft-005.json").read_bytes())
    until(
        "document.getElementById('confirm').open || document.getElementById('sim').dataset.tick==='32'"
    )
    if get("#confirm[open]").count():
        get("#confirm .primary").click()
    wait_scene(32, "rig_access")
    click("mechanics")
    click("toOverlap")
    click("waveInspect")
    get(".instantAlert").wait_for()
    assert get("#instantTime").inner_text() == "3.138 s"
    assert get(".instantChannel svg").count() == 1
    click("instantNext")
    until("document.getElementById('instantTime')?.textContent==='3.140 s'")
    click("instantBack")
    click("waveContact")
    get("#contactSummary").wait_for()
    shot("contact", True)
    contact = json.loads(download("contactData", "contact.json"))
    assert contact["first_contact_sample"] == 1569
    assert contact["reference"]["guard_samples"] == 42
    assert contact["alternative"]["guard_samples"] == 41
    assert 0.034 < contact["peak_tip_delta_mm"] < 0.035
    get("#contactDensity").select_option("0")
    click("runContact")
    get('#contactSummary[data-density="0"]').wait_for()
    zero = json.loads(download("contactData"))
    assert zero["reference"] == zero["alternative"]
    page.set_viewport_size({"width": 320, "height": 760})
    shot("contact-mobile", True)
    click("contactBack")
    get("#wavePlot").wait_for()
    page.keyboard.press("Escape")
    page.set_viewport_size({"width": 1500, "height": 960})
    wait_scene(32, "rig_access")
    print("OK isolated stock feedback and zero-density control", flush=True)
    for language in ["ko", "en"]:
        if language == "en":
            click("language")
            get("html[lang=en]").wait_for()
            wait_scene()
        for tab, marker in [
            ("sim", "#timeline"),
            ("setup", "#create:enabled"),
            ("library", "#items"),
            ("studies", "#batch"),
            ("board", "#ranking"),
        ]:
            goto(tab)
            get(marker).wait_for()
            for w, h in [
                (320, 720),
                (390, 844),
                (768, 1024),
                (1024, 768),
                (1280, 720),
                (1500, 960),
            ]:
                page.set_viewport_size({"width": w, "height": h})
                shot(f"{language}-{tab}-{w}", w in (390, 1500))
                if tab in ("sim", "setup"):
                    assert get("#gl").bounding_box()["height"] >= 160
        goto("sim")
    assert get("html").get_attribute("data-theme") == theme
    assert not errors, errors
    page.close()
    print("OK both languages and six viewport sizes", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        help="Optional destination for screenshots and public example outputs",
    )
    parser.add_argument(
        "--axe",
        type=Path,
        help="Locally installed axe.min.js for automated WCAG checks",
    )
    parser.add_argument("--theme", choices=("light", "dark"), default="light")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    with running(0) as port, sync_playwright() as pw:
        b = pw.chromium.launch(
            args=[
                "--enable-unsafe-swiftshader",
                "--use-angle=swiftshader",
                "--use-gl=angle",
            ]
        )
        try:
            check(b, port, args.out, args.axe, args.theme)
        finally:
            b.close()


if __name__ == "__main__":
    main()
