"""The face: layers and what runs through them, in everybody, and the page with it."""

import json
import re
import struct
import unittest

import numpy as np

from drillbench.benches import BENCHES
from drillbench.face import anatomy, skull
from drillbench.face.model import Atlas, Person
from drillbench.face.shapes import ASSETS, UNIT
from drillbench.studio.serve import BASE, FACE, STATIC

# Standard deviation of the tissue over the bone in adults, mm, as `skull.THICK`.
SPREAD_MM = dict(
    zip(
        skull.THICK,
        (1, 1.5, 1, 3.5, 3, 3, 2, 2.5, 2.5, 2.5, 2, 3, 3, 2.5, 2.5, 6, 3, 7, 6.5, 5, 4),
    )
)
OTHERS = (
    dict(female=0, age=0.5, mix=(0, 1, 0), weight=0.8),
    dict(female=1, age=0.9, mix=(0, 0, 1), weight=-0.6),
)


def read():
    raw = (ASSETS / "face.bin").read_bytes()
    size = struct.unpack("<I", raw[:4])[0]

    def open_(x):
        if isinstance(x, dict) and set(x) == {"type", "at", "n"}:
            return np.frombuffer(raw, x["type"], x["n"], 4 + size + x["at"])
        return x

    head = json.loads(raw[4 : 4 + size])
    head["shared"] = {k: open_(x) for k, x in head["shared"].items()}
    head["people"] = [{k: open_(x) for k, x in p.items()} for p in head["people"]]
    return head


class Beneath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atlas = Atlas()
        cls.people = [Person(cls.atlas, **shape) for shape in ({}, *OTHERS)]

    def test_the_layers_lie_in_order_in_everybody(self):
        near = self.atlas.near_face
        for person in self.people:
            layers = (
                person.epidermis_um / 1000,
                person.skin_mm,
                person.smas_mm,
                person.hard_mm,
            )
            for upper, lower in zip(layers, layers[1:]):
                self.assertTrue((upper < lower)[near].all())

    def test_they_are_as_deep_as_measured(self):
        person = self.people[0]
        for table, values in (
            (anatomy.SKIN_MM, person.skin_mm),
            (anatomy.EPIDERMIS_UM, person.epidermis_um),
            (anatomy.SMAS_MM, person.smas_mm),
        ):
            for (side, a, z), value, about in table:
                with self.subTest(about, value=value):
                    _, h, w = self.atlas.spot(side, a, z)
                    found = w @ values[person.faces[h]]
                    # Over the bridge of the nose there is less room than the mean.
                    room = w @ person.hard_mm[person.faces[h]] - 0.6
                    if table is not anatomy.EPIDERMIS_UM:
                        value = min(value, room)
                    self.assertLess(abs(found / value - 1), 0.12)

    def test_the_tissue_over_the_bone_is_as_thick_as_measured_in_everybody(self):
        for person in self.people:
            near = 0
            for name, (side, (a, z), _) in skull.PLACES.items():
                p = person._spot(side, a, z)
                _, h = person.skin.near([p])
                w = person.skin.weights(np.array([p]), h)[0]
                way = w @ person.down[person.faces[h[0]]]
                mm, _ = person.hard.ray([p], way / np.linalg.norm(way), 60)
                near += abs(mm[0] - skull.THICK[name]) <= SPREAD_MM[name]
            self.assertGreaterEqual(near, 18)  # of 21

    def test_everything_lies_under_the_skin_and_above_the_bone(self):
        for person in self.people:
            for s in self.atlas.structures:
                with self.subTest(s.name, side=s.side):
                    at, _ = person.points(s)
                    half = 0.0 if s.radius is None else s.radius
                    gap = np.linalg.norm(at - person.skin.near(at)[0], axis=1) - half
                    self.assertGreater(gap.min(), 0.4)
                    f, w = person.faces[s.face], s.share[..., None]
                    p = (person.v[f] * w).sum(1)
                    way = (person.down[f] * w).sum(1)
                    way /= np.linalg.norm(way, axis=1, keepdims=True)
                    bone, _ = person.hard.ray(p, way, 99.0)
                    deep = ((at - p) * way).sum(1)
                    self.assertLess((deep > np.maximum(bone, 2.0)).mean(), 0.1)

    def sizes(self):
        """What the document tells of the mean face, in its order."""
        person = self.people[0]

        def find(name):
            s = next(x for x in self.atlas.structures if x.name == name and x.side >= 0)
            return s, *person.points(s)

        def along(name, *places):
            s, at, mm = find(name)
            off = [np.linalg.norm(at - person._spot(*p), axis=1) for p in places]
            i = [d.argmin() for d in off]
            return mm[i], 2 * s.radius[i]

        course = ("s", -101, -200), ("f", 34, -172), ("f", 22.5, -149)
        yield from along("facial artery", *course)
        yield along("superior labial artery", ("f", 1, -168))[0]
        upper, lower = find("zygomaticus major")[1].reshape(2, 36, 9, 3)
        yield [np.linalg.norm(np.diff((upper + lower)[:, 4] / 2, axis=0), axis=1).sum()]
        wide = np.linalg.norm(upper[:, 0] - upper[:, -1], axis=1)[[6, 30]]
        thick = np.linalg.norm(upper[:, 4] - lower[:, 4], axis=1)[[6, 30]]
        yield [*wide, *thick]
        _, at, mm = find("masseter")
        n = len(at) // 2
        thick, z = mm[n:] - mm[:n], at[:n, 2] - person.top
        yield [
            thick[(z > a) & (z < b)].max()
            for a, b in ((-150, -138), (-165, -155), (-182, -172))
        ]
        _, _, mm = find("orbicularis oculi")
        ring = (mm[len(mm) // 2 :] - mm[: len(mm) // 2]).reshape(72, 12).mean(0)
        yield [ring[2:9].min(), ring.max()]
        far = find("corrugator")[1] - person._spot("f", 0, -105.2)
        yield far.max(0)[[0, 2]]

    def test_the_documents_tell_the_sizes_of_this_model(self):
        sizes = list(self.sizes())
        for name in ("FACE_MODEL.md", "en/FACE_MODEL.md"):
            text = (BASE / "docs/product/research" / name).read_text()
            table = [b for b in text.split("\n\n") if b.startswith("|")][1]
            rows = [r.strip("|").split("|") for r in table.splitlines()[2:]]
            self.assertEqual(len(rows), len(sizes))
            for (what, _, told, _), found in zip(rows, sizes):
                with self.subTest(what, document=name):
                    told = re.findall(r"\d+(?:\.\d+)?", told)
                    self.assertEqual(len(told), len(found))
                    for text, mm in zip(told, found):
                        half = 0.5 if "." not in text else 0.05
                        self.assertLessEqual(abs(float(text) - mm), half + 0.011)

    def test_both_sides_are_the_same(self):
        person = self.people[0]
        left = {
            s.name: person.points(s)[0] for s in self.atlas.structures if s.side > 0
        }
        for s in self.atlas.structures:
            if s.side < 0:
                other = person.points(s)[0] * [-1, 1, 1]
                off = np.linalg.norm(other.mean(0) - left[s.name].mean(0))
                self.assertLess(off, 1.0, s.name)


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read()

    def test_the_file_is_whole(self):
        d, shared = self.data, self.data["shared"]
        self.assertEqual(d["format"], "mental-sim.face/1")
        n = int(shared["skin"].max()) + 1
        bodies, last = 0, 0
        for s in d["structures"]:
            self.assertEqual((s["points"][0], s["triangles"][0]), (bodies, last))
            bodies, last = s["points"][1], s["triangles"][1]
            used = shared["bodies"][3 * s["triangles"][0] : 3 * last]
            self.assertEqual((used.min(), used.max()), (s["points"][0], bodies - 1))
            self.assertIn(s["group"], ("muscle", "gland", "fat", *TUBES))
            self.assertTrue(re.search("[가-힣]", s["ko"]), s["name"])
        self.assertEqual(len(shared["bodies"]), 3 * last)
        for p in d["people"]:
            for key, size in (
                ("skin", 3 * n),
                ("down", 3 * n),
                ("smas_mm", n),
                ("hard_mm", n),
                ("bodies", 3 * bodies),
                ("bodies_open", bodies),
                ("hard", 3 * len(shared["kind"])),
            ):
                self.assertEqual(len(p[key]), size, key)
        for place in d["places"]:
            self.assertAlmostEqual(sum(place["share"]), 1, 3)

    def test_it_was_made_by_this_model(self):
        p = self.data["people"][1]
        person = Person(Atlas(), **p["shape"])
        skin = p["skin"].reshape(-1, 3) * UNIT + [0, 0, person.top]
        seen = np.abs(person.v[:, 2] - person.top) < 320
        self.assertLess(np.abs(skin - person.v)[seen].max(), 0.02)
        self.assertLess(np.abs(p["hard_mm"] * UNIT - person.hard_mm).max(), 0.02)
        self.assertLess(np.abs(p["smas_mm"] * UNIT - person.smas_mm).max(), 0.02)
        masseter = next(s for s in self.data["structures"] if s["name"] == "masseter")
        found = p["bodies"].reshape(-1, 3)[slice(*masseter["points"])] * UNIT
        s = next(x for x in person.atlas.structures if x.name == "masseter")
        at = person.points(s)[0] - [0, 0, person.top]
        self.assertLess(np.abs(found - at).max(), 0.02)

    def test_every_address_of_the_page_is_served(self):
        bench = next(b for b in BENCHES if b.id == "face")
        self.assertEqual(STATIC[bench.url][0], FACE / "index.html")
        html = (FACE / "index.html").read_text()
        asked = re.findall(r'(?:src|href)="(/[^"]+)"', html)
        for name in ("face.js", "view.js"):
            text = (FACE / name).read_text()
            asked += ["/" + x for x in re.findall(r'"\./([\w.]+\.js)"', text)]
        self.assertIn("/view3d.js", asked)
        for path in (*asked, "/face.bin"):
            self.assertTrue(STATIC[path][0].is_file(), path)

    def test_it_is_credited_where_it_is_shown(self):
        notice = "BodyParts3D, © The Database Center for Life Science"
        for name in ("NOTICE.md", "assets/face/ATTRIBUTION.md"):
            text = (BASE / name).read_text()
            self.assertIn(notice, text)
            self.assertIn("MakeHuman", text)
        self.assertIn(notice, self.data["credit"])
        self.assertIn("BodyParts3D © DBCLS", (FACE / "index.html").read_text())


TUBES = ("artery", "vein", "nerve")

if __name__ == "__main__":
    unittest.main()
