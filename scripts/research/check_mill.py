"""Play the synthetic lamina in the Studio UI. Requires Playwright/Chromium."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from playwright.sync_api import sync_playwright

from scripts.check_studio import running


def check(browser, port, folder=None, *, theme="light", axe=None, bleed=False):
    base = f"http://127.0.0.1:{port}/"
    p = browser.new_page(viewport={"width": 1500, "height": 960}, accept_downloads=True)
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on(
        "response",
        lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None,
    )
    if axe:
        p.add_init_script(script=axe.read_text())
    p.add_init_script(
        script=r"""(() => {
        window.wetCounts = [];
        new MutationObserver(() => {
            const label = document.getElementById("loadingLabel");
            if (!label || !label.getClientRects().length) return;
            const m = label.textContent.match(/(\d+) \/ (\d+) \((\d+)%\)/);
            if (m && +m[1] !== window.wetCounts.at(-1)?.[0])
                window.wetCounts.push(m.slice(1).map(Number));
        }).observe(document, {childList: true, subtree: true});
    })()"""
    )
    p.set_default_timeout(150_000)
    get = p.locator

    def capture(name, *, audit=False):
        p.wait_for_timeout(180)
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
        assert not errors, errors
        assert get("html").get_attribute("data-theme") == theme
        if audit and axe:
            violations = p.evaluate("""async ()=>(await axe.run(document,{runOnly:{type:'tag',
                values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}})).violations.map(v=>
                [v.id,v.nodes.slice(0,3).map(n=>n.target),v.nodes[0].failureSummary])""")
            assert not violations, (name, violations)
        if folder:
            p.screenshot(path=folder / (name + ".png"), full_page=True)

    def wait_run(name="sweep"):
        get(f'body[aria-busy="false"] #sim[data-preset="{name}"]').wait_for(
            timeout=600_000 if name.startswith("wet-") else 150_000
        )
        assert not get("#lost").is_visible()
        assert not get("#problem").is_visible()

    def stored(name):
        # A run the server has solved before comes at once, without progress.
        r = p.request.post(
            base + "api",
            data=dict(op="mill-progress", preset=name),
            headers={"Origin": base[:-1]},
        ).json()
        return 0 < r["total"] == r["done"]

    def seek(i):
        get("#timeline").evaluate(
            "(el,i)=>{el.value=i;el.dispatchEvent(new Event('change'))}", i
        )
        get(f'#sim[data-tick="{i}"]').wait_for(timeout=12000)

    def check_strength():
        # Measure the image and every ancestor while the source is changing.
        p.click("#play")
        observed = p.evaluate("""() => new Promise(done => {
            const frames = [0, 0], faded = new Set();
            const ids = ["scope", "section"], end = performance.now() + 1100;
            const strength = e => e ? getComputedStyle(e).opacity * strength(e.parentElement) : 1;
            const read = () => ids.forEach(id => {
                if (strength(document.getElementById(id)) < 1) faded.add(id);
            });
            const watched = ids.map((id, i) => {
                const w = new MutationObserver(() => { frames[i]++; read(); });
                w.observe(document.getElementById(id), {attributes:true, attributeFilter:["src"]});
                return w;
            });
            (function look() {
                read();
                if (performance.now() < end || (Math.min(...frames) === 0 &&
                    performance.now() < end + 10000)) return requestAnimationFrame(look);
                watched.forEach(w => w.disconnect());
                done({frames, faded:[...faded]});
            })();
        })""")
        p.click("#play")
        assert not observed["faded"] and min(observed["frames"]) > 0, observed
        print("Playback", theme, observed, flush=True)

    def check_net():
        # Along a line through the spongy layer of the cut plane, bone and
        # marrow alternate. One tone per layer would change at the burr only.
        assert get("#gl").get_attribute("data-net") == "on"
        changes = p.evaluate("""() => {
            const gl = document.getElementById("gl"), c = document.createElement("canvas");
            [c.width, c.height] = [gl.width, gl.height];
            const g = c.getContext("2d");
            g.drawImage(gl, 0, 0);
            const {data} = g.getImageData(0, 0, c.width, c.height);
            let most = 0;
            for (let y = 0; y < c.height; y++) {
                let last = 0, n = 0;
                for (let i = 4 * y * c.width; i < 4 * (y + 1) * c.width; i += 4) {
                    const [r, , b] = data.subarray(i, i + 3);
                    const now = r < 80 ? 0 : r > 1.7 * b ? 1 : r < 1.4 * b ? 2 : 0;
                    if (now && last && now !== last) n++;
                    if (now) last = now;
                }
                most = Math.max(most, n);
            }
            return most;
        }""")
        assert changes >= 6, changes
        print("Changes between bone and marrow along one line", changes, flush=True)

    def check_steel():
        # A polished shaft mirrors the lamps of the room as bright bands. Lamps
        # alone, without a room, give two bands at most.
        turns = p.evaluate("""() => {
            const gl = document.getElementById("gl"), c = document.createElement("canvas");
            [c.width, c.height] = [gl.width, gl.height];
            const g = c.getContext("2d");
            g.drawImage(gl, 0, 0);
            const y = Math.round(0.06 * c.height);
            const {data} = g.getImageData(0, y, c.width, 1);
            let turns = 0, end = null, rising = true;
            for (let i = 0; i < data.length; i += 4) {
                if (data[i + 3] < 255) continue;
                const v = data[i] + data[i + 1] + data[i + 2];
                if (end === null || (rising ? v > end : v < end)) end = v;
                else if (Math.abs(v - end) > 100) {
                    turns++;
                    end = v;
                    rising = !rising;
                }
            }
            return turns;
        }""")
        assert turns >= 5, turns
        print("Bright and dark bands across the shaft", turns, flush=True)

    def check_cloud():
        # Suspended matter fills an area behind the block. Its button hides it.
        assert get("#gl").get_attribute("data-cloud") == "on"
        area = """() => {
            const gl = document.getElementById("gl"), c = document.createElement("canvas");
            [c.width, c.height] = [gl.width, gl.height];
            const g = c.getContext("2d");
            g.drawImage(gl, 0, 0);
            const {data} = g.getImageData(0, 0, c.width, c.height);
            let n = 0;
            for (let i = 3; i < data.length; i += 4) if (data[i] > 5) n++;
            return n / (data.length / 4);
        }"""
        seen = p.evaluate(area)
        p.click("[data-layer='93']")
        bare = p.evaluate(area)
        p.click("[data-layer='93']")
        assert seen > bare + 0.05, (seen, bare)
        print("View covered with and without suspended matter", seen, bare, flush=True)

    def check_waiting(name):
        # A first wet run takes minutes. Meanwhile the page must name the run
        # being computed and must not show two broken pictures.
        get("#path").wait_for()
        seen = p.evaluate("""() => ({
            busy: document.body.getAttribute("aria-busy") === "true",
            path: document.getElementById("path").value,
            figures: document.getElementById("build").textContent !== "" ||
                getComputedStyle(document.getElementById("signals")).visibility === "hidden",
            broken: ["scope", "section"].filter(id => {
                const e = document.getElementById(id);
                return !e.hasAttribute("src") && getComputedStyle(e).visibility !== "hidden";
            })})""")
        if seen["busy"]:
            assert seen["path"] == name and not seen["broken"], seen
            assert seen["figures"], "Readings shown before the first result"

    def check_pace():
        # At 1x, recorded and wall time agree even when the server draws late.
        # A busy machine draws twice a second. Three seconds of that would leave
        # an error of 15 %, so look on until twenty pictures have come.
        assert get("#speed").input_value() == "1"
        seek(12)
        p.click("#play")
        pace = p.evaluate("""() => new Promise(done => {
            const clock = document.getElementById("clock"), marks = [];
            const w = new MutationObserver(() => {
                marks.push([performance.now() / 1000, parseFloat(clock.textContent)]);
                const [a, b] = [marks[0], marks.at(-1)];
                const s = b[0] - a[0];
                if (s < 3 || (s < 7 && marks.length < 20)) return;
                w.disconnect();
                done({pace: (b[1] - a[1]) / (b[0] - a[0]), frames: marks.length});
            });
            w.observe(clock, {childList: true, subtree: true, characterData: true});
        })""")
        p.click("#play")
        assert 0.85 < pace["pace"] < 1.12, pace
        print("Pace", theme, pace, flush=True)

    if bleed:
        for open_valve, name in [
            (True, "wet-sweep-bleed"),
            (False, "wet-sweep-closed"),
        ]:
            known = stored(name)
            if open_valve:
                p.goto(base + "spine?lab=milling&preset=" + name)
                check_waiting(name)
                if theme == "dark":
                    p.click("#theme")
                    get("html[data-theme=dark]").wait_for()
            else:
                p.evaluate("window.wetCounts = []")
                get("#path").select_option(name)
            wait_run(name)
            counts = p.evaluate("window.wetCounts")
            assert known or any(0 < d < n for d, n, _ in counts), counts
            assert all(
                0 <= d <= n == 201 and pct == (100 * d) // n for d, n, pct in counts
            )
            print(name, "progress", len(counts), counts[:1], counts[-1:], flush=True)
            assert "l4-bleed/1" in get("#build").text_content()
            assert get("#metric").input_value() == "pressure_mmhg"
            assert get("#timeline").get_attribute("max") == "200"
            assert "170 mL/min" not in get("#context").text_content()
            for value in ("28", "37"):
                assert value in get("#along").text_content()
                assert get(f'#plot [data-mmhg="{value}"] path').count() == 1
            assert "mmHg" in get("#reading").inner_text()
            assert "정맥로" in get("#eventList").text_content()
            assert get("[data-signal]").count() == 6
            capture(name, audit=True)
            check_strength()
            p.click("#mechanics")
            assert "출혈" in get("#dialog table").inner_text()
            p.click("#closeModal")
            p.click('[data-signal="blood_ml_min"]')
            assert "mL/min" in get("#reading").inner_text()
            assert get("#plot [data-mmhg]").count() == 0
            get("#metric").select_option("blood_pct")
            assert "10 Hz" in get("#mechanics").text_content()
            seek(200)
            p.click("[data-panel=score]")
            summary = get("#reportTable").inner_text()
            assert (
                "저시야" in summary
                and "NaN" not in summary
                and "undefined" not in summary
            )
            capture(name + "-score", audit=True)
            with p.expect_download() as output:
                p.click("#export")
            with np.load(output.value.path(), allow_pickle=False) as data:
                rows = data["fluid"]
                s = json.loads(str(data["summary"]))["saline"]
                assert s["task"] == "l4-bleed/1"
                assert s["lesion"]["pressure_mmhg"] == 28.0 and s["alarm_mmhg"] == 37
                assert bool(rows["on"][-1]) == open_valve
                assert (rows["flow_ml_min"].max() > 0.0) == open_valve
                assert rows["vacuum_mmhg"][-1] == (-80 if open_valve else 0)
                assert rows["field_combined_rgb"].shape == (201, 3)
                assert np.isclose(rows["blood_ml"][-1], s["blood_ml"])
                print(name, "total blood (mL)", s["blood_ml"], flush=True)
            p.click("[data-panel=signals]")
            get("#metric").select_option("pressure_mmhg")
        p.set_viewport_size({"width": 390, "height": 844})
        capture("bleed-mobile", audit=True)
        p.click("#language")
        get("html[lang=en]").wait_for()
        wait_run("wet-sweep-closed")
        assert "Source" in get("#along").text_content()
        capture("bleed-mobile-en", audit=True)
        get("#path").select_option("sweep")
        wait_run()
        assert get("#metric").input_value() == "load_n"
        assert get("#metric [value=pressure_mmhg]").count() == 0
        assert not errors, errors
        p.close()
        print(f"Pressure gauge, blood, playback and both valve states passed ({theme})")
        return

    p.goto(base + "spine?lab=milling")
    wait_run()
    assert get("#timeline").get_attribute("max") == "159"
    assert int(get("#gl").get_attribute("data-grains")) > 0
    assert get("#scope").get_attribute("src").startswith("data:image/jpeg")
    if theme == "dark":
        p.click("#theme")
        get("html[data-theme=dark]").wait_for()
    capture("lamina", audit=True)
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
    check_net()
    check_steel()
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
    capture("through", audit=True)
    with p.expect_download() as output:
        p.click("#export")
    with np.load(output.value.path(), allow_pickle=False) as data:
        s = json.loads(str(data["summary"]))
        assert s["complete"] and len(data["samples"]) == s["steps"]
        assert len(data["parcels"]) == s["parcels"] and s["parcels"] > 0
        assert len(data["frame_tick"]) == 160
    p.click("[data-layer='91']")
    p.click("[data-panel=signals]")
    p.click("#detail")
    for path, final in (("sweep", 200), ("narrow", 104)):
        name = f"wet-{path}-inside"
        p.evaluate("window.wetCounts = []")
        known = stored(name)
        if path == "sweep":
            p.goto(base + "spine?lab=milling&preset=" + name)
        else:
            get("#path").select_option(name)
        check_waiting(name)
        wait_run(name)
        counts = p.evaluate("window.wetCounts")
        assert known or any(0 < d < n for d, n, _ in counts), (name, counts)
        assert all(
            0 <= d <= n == final + 1 and percent == (100 * d) // n
            for d, n, percent in counts
        ), counts
        assert all(x[0] < y[0] for x, y in zip(counts, counts[1:])), counts
        print(name, "progress", len(counts), counts[:1], counts[-1:], flush=True)
        assert get("#timeline").get_attribute("max") == str(final)
        assert "atlas-l4-saline/6" in get("#build").text_content()
        assert "l4-lavage/3" in get("#build").text_content()
        assert get("#metric").input_value() == "floor_visible_pct"
        assert get("#valueDot").get_attribute("visibility") == "visible"
        assert "—" not in get("#scopeNote").text_content()
        assert int(get("#gl").get_attribute("data-sediment")) > 0
        assert int(get("#gl").get_attribute("data-grains")) > 0
        paths = 0

        def mouth():
            return list(map(float, get("#gl").get_attribute("data-mouth").split(",")))

        before = mouth()
        assert abs(before[2] - 30.5) < 1e-4
        # Readout and section share world coordinates. The policy/NPZ retain
        # the stock-relative tool command and actual measured mouth separately.
        shown = get("#toolPosition").text_content().replace(" mm", "").replace("−", "-")
        np.testing.assert_allclose(
            [float(x) for x in shown.split(" · ")], before, atol=0.0051
        )
        active_frame = int(get("#sim").get_attribute("data-tick"))
        start_scope = get("#scope").get_attribute("src")
        assert "10 Hz" in get("#mechanics").text_content()
        p.click("#mechanics")
        assert "부유물" in get("#dialog table").inner_text()
        p.click("#closeModal")
        get("#metric").select_option("load_n")
        assert "500 Hz" in get("#mechanics").text_content()
        get("#metric").select_option("floor_visible_pct")
        capture("wet-" + path, audit=True)
        p.click("#detail")
        capture("wet-site-" + path)
        for at in (active_frame, active_frame + 2, active_frame + 4):
            seek(at)
            paths += int(get("#gl").get_attribute("data-arrivals"))
        assert paths > 0
        assert abs(mouth()[1] - before[1]) > 0.1
        assert get("#scope").get_attribute("src") != start_scope
        p.click("#cut")
        capture("wet-cut-" + path)
        seek(12)
        assert get("#valueDot").get_attribute("visibility") == "hidden"
        assert get("#reading").text_content() == "절삭 후 측정"
        assert "—" in get("#scopeNote").text_content()
        get("#metric").select_option("transmission_pct")
        assert get("#valueDot").get_attribute("visibility") == "visible"
        capture("wet-cloud-" + path)
        check_cloud()
        check_strength()
        check_pace()
        p.click("#detail")
        p.click("#end")
        get(f'#sim[data-tick="{final}"]').wait_for()
        assert mouth()[2] > 35.5
        p.click("[data-panel=score]")
        assert "바닥 가시율" in get("#reportTable").text_content()
        capture("wet-bed-" + path, audit=True)
        p.click("[data-panel=signals]")
        if path == "narrow":
            with p.expect_download() as output:
                p.click("#export")
            with np.load(output.value.path(), allow_pickle=False) as data:
                s = json.loads(str(data["summary"]))
                a = data["fluid"]
                assert s["task"] == "l4-lavage/3" and len(a) == final + 1
                assert not a["floor_valid"][12] and a["floor_valid"][-1]
                assert (
                    abs(s["saline"]["end_floor_visible"] - a["floor_visible"][-1])
                    < 1e-7
                )
                assert a["mouth_mm"][:, 2].min() == -5.0
                assert a["q1_valid"].all()
                np.testing.assert_allclose(
                    a["floor_visible_q1"][-1], s["saline"]["end_floor_visible_q1"]
                )
    p.set_viewport_size({"width": 390, "height": 844})
    capture("wet-mobile", audit=True)
    p.click("#language")
    get("html[lang=en]").wait_for()
    wait_run("wet-narrow-inside")
    assert "Floor" in get("#scopeNote").text_content()
    capture("wet-english", audit=True)
    p.click("#language")
    get("html[lang=ko]").wait_for()
    wait_run("wet-narrow-inside")
    get("#path").select_option("sweep")
    wait_run()
    assert get("#gl").get_attribute("data-mouth") == ""
    assert get("#gl").get_attribute("data-cloud") == "off"
    assert get("#metric").input_value() == "load_n"
    p.click("[data-layer='91']")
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
    print(
        f"M1 and wet playback, actual tube, haze, deposits, two downloads and six presets passed ({theme})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--theme", choices=("light", "dark"), default="light")
    parser.add_argument("--axe", type=Path, help="Local axe.min.js for WCAG checks")
    parser.add_argument(
        "--bleed", action="store_true", help="Check the two pressure presets"
    )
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
            check(b, port, args.out, theme=args.theme, axe=args.axe, bleed=args.bleed)
            print(f"Elapsed {time.monotonic() - start:.2f} s")
        finally:
            b.close()
