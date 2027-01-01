"""The first page in a browser: the body, the list beside it and the ways into a bench.

  python -m scripts.check_studio_home --axe axe.min.js --out .build/home
"""

from argparse import ArgumentParser
from pathlib import Path

from playwright.sync_api import sync_playwright

from scripts.check_studio import running

GPU = "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--use-gl=angle"
# A browser where no page gets a 3D canvas.
NO_3D = "HTMLCanvasElement.prototype.getContext = () => null"
WIDE = dict(width=1440, height=900)


class Check:
    def __init__(self, browser, port, axe=None, out=None):
        self.browser, self.axe, self.out = browser, axe, out
        self.base = f"http://127.0.0.1:{port}"

    def page(self, theme="light", lang="ko", size=WIDE, script="", **settings):
        page = self.browser.new_page(viewport=size, **settings)
        page.set_default_timeout(30000)
        page.add_init_script(
            f"localStorage.setItem('drillbench.theme', '{theme}');"
            f"localStorage.setItem('drillbench.language', '{lang}');{script}"
        )
        self.errors = []
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.on("response", lambda r: r.status >= 400 and self.errors.append(r.url))
        if self.axe:
            page.add_init_script(script=self.axe.read_text())
        page.goto(self.base + "/")
        page.locator("#benches article").first.wait_for()
        return page

    def finish(self, page, name=None):
        if name and self.out:
            page.screenshot(path=self.out / f"{name}.png")
        assert not self.errors, self.errors
        page.close()

    def accessible(self, page):
        if self.axe:
            found = page.evaluate("axe.run()")["violations"]
            assert not found, [(v["id"], v["nodes"]) for v in found]

    def scores(self, page, name, wide):
        """Both robots, the numbers before the score and only one announcement."""
        data = page.evaluate("import('/ui.js').then(({api}) => api('benches'))")
        summary = page.locator("#rank-l4-laminotomy .summary")
        original = summary.inner_text()
        table = data["rounds"]["l4-laminotomy"]
        ranked = [r for r in table["standings"] if r["rank"] is not None]
        harms = [r["harm"] for r in ranked]
        for count in (table["patients"], len(ranked), min(harms), max(harms)):
            assert str(count) in original, original
        picker = page.locator("#robot")
        picker.focus()
        for robot in data["robots"]:
            picker.press("ArrowDown")
            assert picker.input_value() == robot["id"]
            assert page.evaluate("document.activeElement.id") == "robot"
            for task in ("l4-laminotomy", "l4-flavectomy"):
                slot = page.locator("#rank-" + task)
                table = data["rounds"].get(task)
                policy = table and robot["policies"].get(table["task"])
                rows = table["standings"] if table else []
                row = next((r for r in rows if r["agent"] == policy), None)
                if not row:
                    assert slot.locator(".pending").is_visible()
                    assert not slot.locator(".points").count()
                    continue
                assert slot.locator("code").inner_text() == policy
                harmed = f"{row['harm']}/{row['met']}"
                assert slot.locator(".injury strong").inner_text() == harmed
                assert harmed in page.get_by_role("status").inner_text()
                if row["rank"] is not None:
                    assert (
                        slot.locator(".points b").inner_text().replace("−", "-")
                        == f"{row['score']:.2f}"
                    )
                    assert slot.evaluate("""el => {
                        const harm = el.querySelector('.injury strong'), score = el.querySelector('.points b');
                        return (harm.compareDocumentPosition(score) & Node.DOCUMENT_POSITION_FOLLOWING)
                            && parseFloat(getComputedStyle(harm).fontSize) >= parseFloat(getComputedStyle(score).fontSize)
                    }""")
            body = page.locator("#spot-spine")
            assert body.is_visible() == wide
            assert body.get_attribute("aria-hidden") == "true"
            assert not page.locator("#spot-face").text_content()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            self.accessible(page)
            if self.out:
                page.wait_for_timeout(150)
                page.screenshot(
                    path=self.out / f"{name}-{robot['id']}.png", full_page=True
                )
        picker.select_option("")
        assert summary.inner_text() == original
        assert not page.locator("#spot-spine").is_visible()

    def looks(self):
        """Every size, theme and language: nothing is cut off and axe is content."""
        sizes = dict(wide=WIDE, low=dict(width=1280, height=640))
        sizes["small"] = dict(width=390, height=844)
        sizes["phone"] = dict(width=420, height=900)
        for theme in ("light", "dark"):
            for lang in ("ko", "en"):
                for name, size in sizes.items():
                    page = self.page(theme, lang, size)
                    page.locator("#stage.ready").wait_for()
                    page.wait_for_timeout(700)
                    over = "document.documentElement.scrollWidth - innerWidth"
                    assert page.evaluate(over) <= 0, (theme, lang, name)
                    stage = page.locator("#stage").bounding_box()
                    for label in page.locator("#labels [data-region]").all():
                        box = label.bounding_box()
                        left = box["x"] - stage["x"]
                        assert 0 <= left <= stage["width"] - box["width"], box
                    self.accessible(page)
                    if name in ("wide", "phone"):
                        self.scores(page, f"home-{theme}-{lang}-{name}", name == "wide")
                    self.finish(page, f"home-{theme}-{lang}-{name}")
        print("OK four sizes, two themes, two languages and robot scores", flush=True)

    def ranks(self):
        """A remembered track must not send a round link to the wrong leaderboard."""
        page = self.page(
            script="localStorage.setItem('drillbench.track', 'laminotomy')"
        )
        page.locator("#rank-l4-laminotomy a").click()
        page.locator("#ranking").wait_for()
        assert (
            page.locator('[data-track="exam"]').get_attribute("aria-pressed") == "true"
        )
        self.finish(page)
        print("OK the round link opens its leaderboard", flush=True)

    def lit(self, page, bench):
        page.locator(f'[data-bench="{bench}"].on').wait_for()
        assert page.locator("[data-bench].on").count() == 1

    def pointer(self):
        page = self.page()
        page.locator("#stage.ready").wait_for()
        self.lit(page, "spine")
        page.hover('[data-bench="face"]')
        self.lit(page, "face")
        page.wait_for_timeout(1500)
        if self.out:
            page.screenshot(path=self.out / "home-face.png")
        # A place without a bench answers, but leads nowhere.
        dot = page.locator("#leads .on circle").bounding_box()
        page.mouse.click(dot["x"] - 8, dot["y"] + 3)
        page.wait_for_timeout(300)
        assert page.url == self.base + "/", page.url
        page.hover('[data-bench="spine"]')
        self.lit(page, "spine")
        page.wait_for_timeout(1500)
        dot = page.locator("#leads .on circle").bounding_box()
        # Turning the body is not pressing it.
        page.mouse.move(dot["x"] - 8, dot["y"] + 3)
        page.mouse.down()
        page.mouse.move(dot["x"] + 60, dot["y"] + 3, steps=4)
        page.mouse.up()
        page.wait_for_timeout(1500)
        assert page.url == self.base + "/", page.url
        dot = page.locator("#leads .on circle").bounding_box()
        page.mouse.click(dot["x"] - 4, dot["y"] + 3)
        page.wait_for_url(self.base + "/spine")
        page.locator(".brand").click()
        page.wait_for_url(self.base + "/")
        self.finish(page)
        print("OK turn, press the spine, enter and come back", flush=True)

    def keyboard(self):
        page = self.page()
        page.locator("#stage.ready").wait_for()
        for _ in range(12):
            page.keyboard.press("Tab")
            if page.evaluate("document.activeElement.matches('.go')"):
                break
        self.lit(page, "spine")
        page.keyboard.press("Enter")
        page.wait_for_url(self.base + "/spine")
        self.finish(page)
        page = self.page(reduced_motion="reduce")
        page.locator("#stage.ready").wait_for()
        page.locator(".go").click()
        page.wait_for_url(self.base + "/spine", timeout=5000)
        self.finish(page)
        page = self.page(script=NO_3D)
        page.locator("#stage").wait_for(state="hidden")
        page.locator(".go").click()
        page.wait_for_url(self.base + "/spine")
        self.finish(page)
        print("OK keyboard, reduced motion, no 3D", flush=True)

    def old_addresses(self):
        page = self.page()
        for old, new, shown in (
            ("/#leaderboard", "/spine#leaderboard", "#ranking"),
            ("/?page=studies", "/?page=studies", "#studies"),
        ):
            page.goto(self.base + old)
            page.locator(shown).wait_for()
            assert page.url == self.base + new, page.url
        self.finish(page)
        print("OK old addresses", flush=True)


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=0, help="of a server that runs")
    p.add_argument("--axe", type=Path, help="axe.min.js, for the WCAG rules")
    p.add_argument("--out", type=Path, help="folder for pictures")
    args = p.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    with running(args.port) as port, sync_playwright() as pw:
        browser = pw.chromium.launch(args=GPU)
        try:
            check = Check(browser, port, args.axe, args.out)
            check.looks()
            check.ranks()
            check.pointer()
            check.keyboard()
            check.old_addresses()
        finally:
            browser.close()


if __name__ == "__main__":
    main()
