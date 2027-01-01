import json
from pathlib import Path
import unittest

from drillbench.studio.laminotomy import PLAN
from scripts.research import laminotomy_laminae as laminae
from scripts.research import laminotomy_levels as levels


class Plan(unittest.TestCase):
    def test_these_laminae_are_new(self):
        new = levels.places()
        old = [p for split in laminae.TRIED for p in laminae.places(split)]
        self.assertEqual((len(new), len(old)), (44, 22))
        self.assertFalse({p.site for p in new} & {p.site for p in old})

    def test_seven_steep_ones_are_thin_at_the_other_end(self):
        def ends(places):
            rows = [vars(p) for p in places]
            return [levels.thin_end(r) for r in rows if laminae.steepness(r)]

        old = [p for split in laminae.TRIED for p in laminae.places(split)]
        self.assertEqual(set(ends(old)), {"head"})
        self.assertEqual(ends(levels.places()).count("head"), 12)
        self.assertEqual(ends(levels.places()).count("tail"), 7)

    def test_every_lamina_gets_the_same_runs(self):
        jobs = list(levels.jobs())
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(len(jobs), 44 * (4 * 2 * 2 + 2 * 2 * 4))

    def test_the_lens_is_judged_by_the_thin_end(self):
        """Made-up runs in which a robot fails when it looks from above the thin end."""
        rows = []
        for place in levels.places():
            for _, way, lens, breath, at, off in levels.jobs():
                if _ != place:
                    continue
                r = dict(vars(place), way=way, breath_mm=breath, at=at)
                r.update(dict(lens=lens) if lens else {}, first_mm=0.1)
                r.update(dict(off_deg=off[0], off_mm=off[1]) if any(off) else {})
                if laminae.steepness(r) and lens == levels.thin_end(r):
                    r["first_mm"] = 0.9
                rows.append(r)
        near, n, far, m, people, chance = levels.answers(rows)["lens"]
        self.assertEqual((near, n, far, m, people), (76, 76, 0, 76, 11))
        self.assertEqual(chance, 2 / 2**11)
        self.assertEqual(levels.answers(rows)["wrong"][-1], 1.0)


class Quick(unittest.TestCase):
    def test_the_quick_solver_repeats_a_published_run(self):
        old = next(
            r
            for r in laminae.load("evaluation")
            if (r["site"], r["way"], r["breath_mm"]) == ("254-L4-R", "level", 1.1)
        )
        place = next(p for p in laminae.places("evaluation") if p.site == old["site"])
        new = levels.attempt(place, "level", None, old["breath_mm"], old["at"], (0, 0))
        self.assertEqual(new, old)


class Saved(unittest.TestCase):
    def setUp(self):
        self.rows = levels.load()

    def test_every_planned_run_is_there_once(self):
        data = json.loads(levels.SAVED.read_text())
        self.assertEqual(data["format"], levels.FORMAT)
        key = [
            (
                *(r["site"], r["way"], r.get("lens"), r["breath_mm"], r["at"]),
                (r.get("off_deg", 0.0), r.get("off_mm", 0.0)),
            )
            for r in self.rows
        ]
        self.assertEqual(len(set(key)), len(key))
        self.assertEqual(set(key), {(p.site, *job) for p, *job in levels.jobs()})

    def test_the_answers_are_those_of_the_document(self):
        """Two of the three expectations held. The other one is not hidden."""
        found = levels.answers(self.rows)
        self.assertEqual(found["lens"][:5], (49, 76, 0, 76, 11))
        self.assertEqual(found["wrong"][:5], (25, 352, 1, 352, 11))
        self.assertEqual(found["tilt"][:5], (25, 176, 0, 176, 11))
        text = Path("docs/product/research/TILT.md").read_text().replace("\n", " ")
        for part in ("76번 중 0번", "352번 중 1번", "176번 중 0번"):
            self.assertIn(part, " ".join(text.split()))
        for *_, chance in found.values():
            self.assertLess(chance, 0.005)
        for r in self.rows:
            if r["way"] == "wary" or levels.method(r) == "beyond":
                self.assertGreaterEqual(r["opened_mm2"], PLAN.need_mm2, r)

    def test_the_document_shows_both_tables(self):
        text = Path("docs/product/research/TILT.md").read_text()
        self.assertIn(levels.slips(laminae.load("off"), self.rows), text)
        self.assertIn(levels.looking(*levels.parts()), text)


if __name__ == "__main__":
    unittest.main()
