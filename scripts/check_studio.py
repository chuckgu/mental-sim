"""Browser acceptance tests against the product service and real rendered frames."""

import argparse
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
import time
from threading import Thread
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright
from drillbench.studio.bench import OUTPUT
from drillbench.studio.serve import Server, Service


@contextmanager
def running(port):
    if port:
        yield port
        return
    with TemporaryDirectory() as workspace, ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        server.service = Service(workspace)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()
            server.service.close()


def check(browser, port):
    p = browser.new_page(viewport={"width": 1440, "height": 940})
    errors = []
    p.on("pageerror", lambda error: errors.append(str(error)))
    p.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
    p.set_default_timeout(35000)
    p.goto(f"http://127.0.0.1:{port}/classic")

    def until(expression):
        deadline = time.monotonic() + 35
        while time.monotonic()<deadline:
            if p.evaluate(expression):
                return
            p.wait_for_timeout(50)
        raise AssertionError((expression, errors))

    def frame(k, path=0, case="005"):
        until(f"""!document.body.hasAttribute('aria-busy') &&
            window.packet?.stats.step==={k} && packet.index==={path} && loaded==='{case}'""")
        assert p.evaluate("""packet.stats.cut===packet.trace[packet.tick].cut &&
            packet.stats.step===packet.tick && renderer.info.render.calls>0 &&
            ['scope','section'].every(id=>document.getElementById(id).naturalWidth>0)""")

    def capture(name):
        p.wait_for_timeout(220)
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
        p.screenshot(path=OUTPUT / (name + ".png"), full_page=True)

    until("window.packet && !document.body.hasAttribute('aria-busy')")
    assert p.evaluate(
        "packet.project.policy==='contact' && packet.tick===85 && mode==='interface'"
    )
    frame(85)
    assert p.evaluate("packet.stats.ligament_load>0 && packet.stats.peak_drill_load>0")
    capture("contact/view")
    p.click("#control")
    until("window.packet?.compare===1")
    frame(85)
    assert p.evaluate("packet.other[85].cut===0 && packet.other[85].status==='bone'")
    capture("contact/comparison")
    p.select_option("#path", "1")
    frame(85, 1)
    assert p.evaluate(
        "packet.stats.ligament_load===0 && packet.scores[1].probe_contact===false"
    )
    assert p.is_visible("#tipOffscreen")
    capture("contact/intact")
    p.select_option("#path", "0")
    frame(85)
    p.click("#evaluate")
    capture("contact/evaluation")
    p.click("#monitor")
    p.click("#home")
    frame(0)
    p.click("#jump")
    frame(85)
    p.reload()
    frame(85)
    assert p.evaluate("packet.compare===1 && packet.other[85].cut===0")
    p.set_viewport_size({"width": 390, "height": 844})
    capture("contact/mobile")
    p.set_viewport_size({"width": 1440, "height": 940})
    p.select_option("#policy", "exchange")
    p.click("#create")
    frame(30)
    assert p.is_hidden("#contactbar")
    capture("studio")
    for name in ("arm", "detail", "cut"):
        p.click(f"[data-cam={name}]")
        capture(name)
    p.click("[data-layer='71']")
    assert p.evaluate("moving.filter(m=>m.userData.tag===71).every(m=>!m.visible)")
    p.click("[data-layer='71']")
    p.click("#scope")
    assert p.is_visible("dialog[open]")
    p.keyboard.press("Escape")
    p.select_option("#action", "lift")
    p.select_option("#count", "10")
    p.click("#fork")
    frame(40, 1)
    assert p.evaluate("packet.stats.cut<packet.other[40].cut")
    capture("branch")
    p.click("#evaluate")
    assert p.is_visible("#scores")
    capture("evaluation")
    with p.expect_download() as output:
        p.click("#export")
    results = json.loads(output.value.path().read_text())
    assert len(results["traces"]) == 2
    assert results["traces"][1][40]["cut"] == p.evaluate("packet.stats.cut")
    assert results["scores"] == p.evaluate("packet.scores")
    assert results["scores"][0]["complete"] and not results["scores"][1]["complete"]
    p.click("#monitor")
    with p.expect_download() as d:
        p.click("#save")
    data = json.loads(d.value.path().read_text())
    assert data["index"] == 1 and data["tick"] == 40
    # Simulate an unavailable server on the first restore after a restart.
    p.route("**/api", lambda route: route.abort(), times=1)
    p.reload()
    until("!document.body.hasAttribute('aria-busy')")
    assert p.evaluate("JSON.parse(localStorage.getItem(KEY))") == data
    with p.expect_download() as recovery:
        p.click("#recover")
    assert json.loads(recovery.value.path().read_text()) == data
    p.click("#retry")
    frame(40, 1)
    p.reload()
    frame(40, 1)
    p.select_option("#path", "0")
    frame(40)
    p.click("#next")
    frame(41)
    p.click("#end")
    frame(105)
    assert p.is_disabled("#fork")
    p.click("#home")
    frame(0)
    p.click("#play")
    until("packet.tick>0")
    p.click("#play")
    until("!document.body.hasAttribute('aria-busy')")
    p.select_option("#case", "111")
    p.select_option("#lag", "1")
    p.click("#create")
    frame(30, 0, "111")
    assert p.evaluate("packet.project.lag===1 && packet.project.paths.length===1")
    p.set_input_files("#file", d.value.path())
    frame(40, 1)
    assert (
        p.evaluate("packet.project.paths[1].digest")
        == data["project"]["paths"][1]["digest"]
    )
    p.set_viewport_size({"width": 390, "height": 844})
    capture("mobile")
    original=p.evaluate("localStorage.getItem(KEY)")
    p.goto(f"http://127.0.0.1:{port}/?lab=contact")
    until("window.packet && !document.body.hasAttribute('aria-busy')")
    assert p.evaluate("packet.project.policy==='contact' && packet.tick===85")
    assert p.evaluate("localStorage.getItem('drillbench.studio.v1')")==original
    assert not errors, errors
    p.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    (OUTPUT / "contact").mkdir(exist_ok=True, parents=True)
    with running(parser.parse_args().port) as port, sync_playwright() as pw:
        b = pw.chromium.launch(
            args=[
                "--enable-unsafe-swiftshader",
                "--use-angle=swiftshader",
                "--use-gl=angle",
            ]
        )
        check(b, port)
        b.close()
    print("OK Studio · synchronized views, branches, projects, playback and mobile")


if __name__ == "__main__":
    main()
