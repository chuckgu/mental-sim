"""Both looks must stay complete, readable and free of stray colours."""

from pathlib import Path
import re
import unittest

from drillbench.studio.serve import STATIC

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "web/studio/research"
SHEET = (APP / "research.css").read_text()
BOARD = (ROOT / "web/studio/standings/style.css").read_text()
COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|:\s*(?:white|black)\b")
# Data colours and shapes. They do not change with the look or are set by it as a whole.
SHARED = {"--flow-open", "--flow-sealed", "--heat-mid", "--heat-high"}
SHARED |= {"--axis-r", "--halo"}
TEXT = ("--text", "--soft", "--muted", "--quiet", "--accent", "--amber", "--red")
SURFACE = ("--base", "--panel", "--raised", "--sub", "--field")
SCREEN_TEXT = ("text", "muted", "accent", "limit", "risk")


def tokens(sheet):
    """Token values of the default look, then the same with the dark ones applied."""
    sheet = re.sub(r"/\*.*?\*/", "", sheet, flags=re.S)
    found = []
    for name in (r":root", r':root\[data-theme="dark"\]'):
        body = re.search(name + r"\s*\{(.*?)\}", sheet, re.S).group(1)
        found.append(dict(re.findall(r"(--[\w-]+):\s*([^;]+);", body)))
    return found[0], found[1], {**found[0], **found[1]}


def contrast(a, b):
    def light(colour):
        c = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    low, high = sorted((light(a), light(b)))
    return (high + 0.05) / (low + 0.05)


class Looks(unittest.TestCase):
    def test_every_interface_colour_has_a_dark_value(self):
        light, dark, _ = tokens(SHEET)
        self.assertLessEqual(set(dark), set(light))
        single = {k for k, v in light.items() if COLOUR.search(":" + v)} - set(dark)
        self.assertEqual(single, SHARED)

    def test_colours_live_only_in_the_token_blocks(self):
        for sheet in (SHEET, BOARD):
            rest = re.sub(r"/\*.*?\*/", "", sheet, flags=re.S)
            rest = re.sub(r':root(\[data-theme="dark"\])?\s*\{.*?\}', "", rest, flags=re.S)
            self.assertEqual(COLOUR.findall(rest), [])
        # The 3D view and image overlays hold data colours. Nothing else may.
        for path in APP.glob("*.js"):
            if path.stem not in ("appearance", "view", "planes", "review", "sac", "micro"):
                found = re.findall(r"[\"'](?:#[0-9a-fA-F]{3,8}|white|black)[\"']|0x[0-9a-fA-F]{6}", path.read_text())
                self.assertEqual(found, [], path.name)

    def test_text_is_readable_in_both_looks(self):
        light, _, dark = tokens(SHEET)
        for look in (light, dark):
            pairs = [(t, s) for t in TEXT for s in SURFACE]
            pairs += [("--text", "--hover"), ("--muted", "--hover")]
            pairs += [("--accent", "--tint"), ("--go-text", "--go")]
            pairs += [("--red-text", "--red-tint"), ("--red", "--red-tint")]
            pairs += [("--screen-" + t, "--screen") for t in SCREEN_TEXT]
            for text, surface in pairs:
                with self.subTest(text=text, surface=surface):
                    self.assertGreaterEqual(contrast(look[text], look[surface]), 4.5)

    def test_names_resolve(self):
        scripts = "".join(p.read_text() for p in APP.glob("*.js"))
        for sheet, code in ((SHEET, scripts), (BOARD, "")):
            used = set(re.findall(r"var\((--[\w-]+)", sheet + code))
            known = set(re.findall(r"(--[\w-]+)\s*:", sheet))
            known |= set(re.findall(r'setProperty\("(--[\w-]+)"', code))
            self.assertEqual(used - known, set())

    def test_exported_ranking_uses_the_same_values(self):
        for ours, theirs in zip(tokens(SHEET), tokens(BOARD)):
            for name, value in theirs.items():
                self.assertEqual(value, ours.get(name), name)

    def test_3d_looks_match(self):
        code = (APP / "appearance.js").read_text()
        light, dark = (
            set(re.findall(r"(\w+): 0x", re.search(name + r": \{(.*?)\}", code, re.S).group(1)))
            for name in ("light", "dark")
        )
        self.assertEqual(light, dark)
        view = "".join(
            (APP / (n + ".js")).read_text() for n in ("view", "planes", "lamps")
        )
        named = set(re.findall(r"look\(\)\.(\w+)", view))
        named |= set(re.findall(r'(?:finish|metal|paint)\("(\w+)"', view))
        named |= set(re.findall(r'block\([^"\n]*"(\w+)"\)', view))
        named |= set(re.findall(r'^  \[-?\d+, \d+, [\d.]+, "(\w+)"\],$', view, re.M))
        self.assertEqual(named, light)

    def test_locked_pictures_keep_their_strength(self):
        # Locked buttons are dimmed. A picture inside one would let the page show through.
        code = "".join(p.read_text() for p in APP.glob("*.js"))
        parts = re.findall(r'<button class="([\w ]+)"((?:(?!</button>).)*)', code, re.S)
        cards = {names.split()[0] for names, body in parts if "<img" in body}
        self.assertIn("feed", cards)
        for name in cards:
            self.assertRegex(SHEET, rf"\.{name}:disabled\s*\{{\s*opacity: 1;", name)

    def test_theme_is_chosen_before_the_first_paint(self):
        page = (APP / "index.html").read_text()
        script = '<script src="/theme.js"></script>'
        self.assertLess(page.index(script), page.index("/research.css"))
        code = (APP / "theme.js").read_text()
        self.assertIn('saved === "dark" ? "dark" : "light"', code)
        self.assertNotIn("prefers-color-scheme", code + SHEET)

    def test_server_lists_every_file(self):
        served = {path for path, _ in STATIC.values()}
        for path in [*APP.glob("*.js"), *(APP / "fonts").iterdir()]:
            self.assertIn(path, served)
        for path in served:
            self.assertTrue(path.is_file(), path)


if __name__ == "__main__":
    unittest.main()
