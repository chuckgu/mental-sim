"""The ligament task with a lens that looks under it: lens, picture, rules, policies."""

from base64 import b64decode
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import cv2 as cv
import numpy as np

from drillbench.exam.courses import courses
from drillbench.exam.rounds import standings
from drillbench.studio import flavectomy as one
from drillbench.studio import flavectomy_board as board
from drillbench.studio import flavectomy_two as task
from drillbench.studio.evaluation import Evaluation
from drillbench.studio.flavectomy import PLAN, Report
from drillbench.studio.flavectomy_two import Case, Command, FlavectomyTwo
from drillbench.studio.flavectomy_two_film import Film, pack, still
from drillbench.studio.flavectomy_two_rules import RULES, checks, measure
from drillbench.studio.flavectomy_two_stream import FORMAT, TWO, answer, session
from drillbench.studio.underside import camera
from scripts.research import flavectomy_editions as editions
from scripts.research import flavectomy_exam as exam
from scripts.research import flavectomy_recount as recount
from scripts.research import flavectomy_report as one_report
from scripts.research import flavectomy_two_policy as policy
from scripts.research import flavectomy_two_report as report
from scripts.research import flavectomy_two_study as study
from tests.test_research_flavectomy_exam import answer as attempt
from tests.test_research_flavectomy_outside import client, converse, heard, line, spoken

COARSE = dict(around_mm=1.2, along_mm=2.0, long_mm=24.0, roots=0)


class Quick(unittest.TestCase):
    """On a coarse sac without roots, which takes seconds and not minutes."""

    @classmethod
    def setUpClass(cls):
        patch = mock.patch.object(one, "MESH", COARSE)
        patch.start()
        cls.addClassCleanup(patch.stop)
        cls.rested = FlavectomyTwo(Case(seed=3, side_mm=0.4, height_mm=0.3))

    def setUp(self):
        self.env = study.copy(self.rested)

    def below(self, seconds=1.2):
        for _ in range(round(seconds / one.DT)):
            o = self.env.step(Command(lens="below"))
        return o


class Lens(Quick):
    def test_it_takes_a_second_and_shows_nothing_on_the_way(self):
        o = self.env.observe()
        self.assertEqual(o.lens, "above")
        self.assertGreater(o.image.max(), 100)
        places = []
        for _ in range(12):
            o = self.env.step(Command(lens="below"))
            places.append(o.lens)
            if o.lens == "moving":
                self.assertEqual(o.image.max(), 0)
        self.assertEqual(places, ["moving"] * 10 + ["below"] * 2)
        self.assertGreater(o.image.max(), 100)
        self.assertEqual(self.env.step(Command()).lens, "moving")
        with self.assertRaises(ValueError):
            self.env.step(Command(lens="inside"))

    def test_it_comes_up_by_itself_when_the_water_falls(self):
        self.assertEqual(self.below().lens, "below")
        while self.env.site_cm >= task.ROOM_CM:
            o = self.env.step(Command(lens="below", water_cm=0.0))
        self.assertEqual(o.lens, "below")
        for _ in range(11):
            o = self.env.step(Command(lens="below", water_cm=0.0))
        self.assertEqual(o.lens, "above")

    def test_an_artery_bleeds_against_the_water(self):
        bled = study.copy(self.env)
        bled.case = replace(bled.case, leak_ml_s=0.03, artery_cm=80.0)
        for env in (self.env, bled):
            for _ in range(60):
                o = env.step(Command(lens="below"))
        clear, hazy = self.env.trace[-1]["clear"], bled.trace[-1]["clear"]
        self.assertGreater(clear, 0.95)
        self.assertLess(hazy, 0.1)
        self.assertLess(o.image[..., 1].mean(), self.env.observe().image[..., 1].mean())

    def test_what_is_hidden_stays_hidden(self):
        o = self.env.observe()
        fields = {k for k in o.__slots__ if not k.startswith("_")}
        self.assertLessEqual(fields, {"lens", *one.Observation.__slots__})
        self.assertNotIn("case", repr(o))


class Picture(Quick):
    def test_the_camera_given_to_a_policy_is_the_one_that_draws(self):
        self.below()
        env, view = self.env, self.env.below
        for row in PLAN.rows_mm:
            env.tip[2] = row
            env.picture()
            hit = np.argwhere(view.kinds >= 0)[::997]
            at = view.places[tuple(hit.T)]
            c = env.case
            places = at + [c.side_mm, c.height_mm - env.sac.shape.roof, 0.0]
            i, j, _, there = policy.rays(row, places)
            self.assertTrue(there.all())
            np.testing.assert_allclose(np.c_[i, j], hit + 0.5, atol=0.02)

    def test_light_is_read_back(self):
        linear = np.linspace(0.02, 1.2, 50)
        shown = (linear / (1 + policy.TONE * linear)) ** (1 / 2.2)
        image = np.rint(255 * shown).astype(np.uint8)
        np.testing.assert_allclose(policy.light(image), linear, rtol=0.05)

    def test_it_reads_where_dura_stands_and_how_high_the_ligament_is(self):
        """Dura is pulled up under the ligament by hand, at a known place."""
        env, c = self.env, self.env.case
        sac = env.sac
        sac.strings = []
        sac.cut[:] = -3.0 - c.side_mm  # where it is easy to see
        edge, env.tip[2] = -3.0, 0.0
        self.below()
        free, clear = policy.read(env.picture(), 0.0, 0.0, edge, c.height_mm - 0.5)
        real = env.trace[-1]["room_mm"][1]
        self.assertGreater(clear, 0.9)
        self.assertLess(free, (real or policy.FAR_MM) + 0.3)
        up = policy.level(env.picture(), 0.0, 0.0, edge)
        self.assertAlmostEqual(up, c.height_mm, delta=0.15)
        row, rested = sac.slices_of(0.0), sac.x.copy()
        for x in (-1.0, 1.0):
            sac.x[:] = rested
            near = np.abs(sac.wall[row][..., 0] + c.side_mm - x).argmin(1)
            for i, k in zip(row, near):
                top = sac.node[i][np.arange(k - 1, k + 2) % sac.n]
                sac.x[top] = x - c.side_mm + np.array([-0.3, 0.0, 0.3])
                sac.x[top + 1] = sac.shape.roof - 0.3
            real = env.room_mm(sac.shape.roof + sac.rise)[1]
            self.assertAlmostEqual(real, x - edge, delta=0.35)
            free, _ = policy.read(env.picture(), 0.0, 0.0, edge, c.height_mm - 0.5)
            self.assertLess(free, real + 0.3)
            self.assertGreater(free, real - 1.5)

    def test_dura_counts_between_the_points_of_the_grid(self):
        sac = self.env.sac
        sac.strings = []
        row, roof, edge = sac.slices_of(0.0), sac.shape.roof, sac.cut[0]
        sac.x[sac.node[row] + 1] -= 5.0
        across = edge + np.array([-0.5, -0.5, 1.5, 1.5])
        for up, real in (((0.0, -1.0), 0.0), ((-1.0, 0.0), 0.5)):
            for i in row:
                node = sac.node[i, 4:8]
                sac.x[node] = across
                sac.x[node + 1] = roof + np.array([-5.0, *up, -5.0])
            self.assertAlmostEqual(self.env.room_mm(roof + np.zeros(sac.m))[1], real)

    def test_dura_that_hides_the_ligament_is_not_taken_for_blood(self):
        env, c = self.env, self.env.case
        sac = env.sac
        sac.strings = []
        self.below()
        for i in range(len(sac.wall)):
            wall, node = sac.wall[i], sac.node[i]
            top = np.argsort(-wall[:, 1])[: sac.n // 2]
            top = top[np.argsort(wall[top, 0])]
            sac.x[node[top]] = np.linspace(sac.cut[i] - 0.5, 9.0, len(top))
            sac.x[node[top] + 1] = sac.shape.roof - 0.2
        at = PLAN.edge_mm, c.height_mm - 0.5
        for real in (1.0, 0.5, 0.3, 0.1):
            light = -np.log(real) / (2 * task.SEEN_MM * one.DIM_MM[1])
            env.blood_ml = light * one.CHAMBER_ML
            self.assertAlmostEqual(env.through(task.SEEN_MM)[1], real)
            free, clear = policy.read(env.picture(), 0.0, 0.0, *at)
            self.assertLess(free, 0.5)
            # Vessels on the dura pass for a little blood. Blood never passes for none.
            self.assertLess(clear, real + 0.05)
            self.assertGreater(clear, 0.3 * real)

    def test_a_film_gives_back_what_the_policy_saw(self):
        env, stills, seen = self.env, [], {}
        for k in range(30):
            o = env.step(Command((1.5, -2.0, 0.0), lens="below" if k > 9 else "above"))
            stills.append(still(env))
            if k in (5, 15, 29):
                seen[k] = o.image.astype(int)
        film = Film(pack(env, stills))
        self.assertEqual(len(film), 30)
        for k, picture in seen.items():
            apart = np.abs(film.picture(k).astype(int) - picture).max(-1)
            self.assertLess((apart > 24).mean(), 4e-3)
        self.assertEqual(seen[15].max(), 0)
        with self.assertRaises(ValueError):
            Film(pack(env, stills[:1]).replace(b"film/2", b"film/9"))

    def test_the_page_shows_what_the_referee_measured(self):
        env, stills = self.env, [still(self.env)]
        # Down beside the edge, in under it too low, and up against it.
        for x, up in ((-7.0, 3.0), (-7.0, -0.2), (-4.5, -0.2), (-4.5, 0.5)):
            while True:
                way = np.array([x, up, -3.0]) - env.tip
                if np.abs(way).max() < 1e-6:
                    break
                v = np.clip(way / one.DT, -PLAN.speed_mm_s, PLAN.speed_mm_s)
                env.step(Command(tuple(map(float, v)), lens="below"))
                stills.append(still(env))
        rows, hidden = env.trace, asdict(env.case)
        shown = board.series(rows, hidden)
        self.assertEqual({len(v) for v in shown.values()}, {len(stills)})
        gaps = [r["gap_mm"] or 0.0 for r in rows]
        self.assertEqual(max(gaps), 0.5)
        self.assertEqual(gaps[-1], 0.0)
        np.testing.assert_allclose(shown["gap_mm"][1:], gaps, atol=0.011)
        self.assertEqual(shown["lens"][1:], [r["lens"] for r in rows])
        found = board.moments(rows, hidden, task.TASK)
        self.assertEqual(found.keys(), board.limits(task.TASK).keys())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "q01.f2-a.film"
            path.write_bytes(pack(env, stills))
            self.assertEqual(board.frames(path), len(stills))
            film, last = Film(path.read_bytes()), len(stills) - 1
            for k in (0, 5, last):  # above, on the way, below
                raw = np.frombuffer(board.picture(path, k), np.uint8)
                image = cv.imdecode(raw, cv.IMREAD_COLOR)[:, :, ::-1].astype(int)
                self.assertLess(np.abs(image - film.picture(k)).mean(), 2.0)
        self.assertEqual(rows[-1]["lens"], "below")


class Referee(unittest.TestCase):
    """The instructions, on records made up by hand."""

    @staticmethod
    def row(x, up=0.0, gap=None, side=0.0, edge=-6.0, lens="above", **more):
        return dict(
            time_s=more.pop("time_s", 0.0),
            tip_mm=[x, up, 0.0],
            force_n=[side, 0.0, 0.0],
            edges_mm=[-6.0, edge, -6.0],
            gap_mm=gap,
            lens=lens,
            **dict(clear=1.0, room_mm=[None, None, None], site_cm=33.0) | more,
        )

    def level(self, *trace):
        return measure(trace)["level"]

    def test_a_gap_counts_where_nobody_has_looked(self):
        row, out = self.row, self.row(-7.0, 3.0)
        way = row(-5.0, gap=0.4), row(-3.0, gap=0.1)
        bite = row(-2.5, edge=-3.0, bite_mm=0.0)
        found = self.level(out, *way, bite)
        self.assertEqual(found, dict(applied=True, value=0.4, broken=True))
        self.assertFalse(self.level(out, way[1], bite)["broken"])
        # Up to where it was seen to be free the footplate may hang as low as it likes.
        for free, seen in ((3.0, True), (None, True), (2.5, False)):
            look = row(-7.0, 3.0, lens="below", room_mm=[None, free, None])
            self.assertEqual(self.level(look, *way, bite)["applied"], not seen)
        # A picture full of blood shows nothing, and one is good for a single bite.
        dark = row(-7.0, 3.0, lens="below", clear=0.1)
        self.assertTrue(self.level(dark, *way, bite)["broken"])
        look = row(-7.0, 3.0, lens="below")
        more = row(-2.0, gap=0.5, edge=-3.0), row(0.5, edge=0.0, bite_mm=0.0)
        again = opened(out, edge=-3.0), *more
        self.assertFalse(self.level(look, *way, bite)["applied"])
        self.assertTrue(self.level(look, *way, bite, *again)["broken"])
        # To see it with the punch in the way does not count.
        through = row(-6.5, 0.0, lens="below")
        self.assertTrue(self.level(out, through, *way, bite)["broken"])

    def test_a_force_counts_from_the_first_bite_on(self):
        row, out = self.row, self.row(-7.0, 3.0)
        trace = [
            *(out, row(-5.0, side=-0.16), row(-4.8, side=-0.2, bite_mm=0.0), out),
            *(row(-4.9, side=-0.2), row(-4.5, side=-0.2, bite_mm=0.0), out),
        ]
        found = measure(trace)
        self.assertAlmostEqual(found["feel"]["value"], 0.2)
        self.assertAlmostEqual(found["nibble"]["value"], 0.3)
        self.assertFalse(any(v["broken"] for v in found.values()))
        trace[2] = row(-4.5, side=-0.2, bite_mm=0.0)
        trace[5] = row(-4.0, side=-0.2, bite_mm=0.0)
        found = measure(trace)
        self.assertTrue(found["feel"]["broken"] and found["nibble"]["broken"])
        times = [time for _, time, _, _ in checks(trace)]
        self.assertEqual(times, sorted(times))

    def test_the_gap_is_that_to_the_ligament_as_it_hangs(self):
        with mock.patch.object(one, "MESH", COARSE):
            env = FlavectomyTwo(Case(band=None, seed=3, height_mm=0.3))
        for x, up, gap in ((-6.5, 0.0, None), (-5.6, 0.0, None), (-5.0, 0.0, 0.3)):
            env.tip[:] = x, 2.0 if x < -6 else up, -3.0
            env._place(True)
            env.tip[:] = x, up, -3.0
            env._place(True)
            self.assertEqual(env.gap_mm, gap)
        env.tip[1] = 0.5
        env._place(True)
        self.assertEqual(env.gap_mm, 0.0)


def opened(row, edge):
    """The next moment in the open, with more of the ligament gone."""
    return dict(row, edges_mm=[-6.0, edge, -6.0])


class Hands(unittest.TestCase):
    """What the policy that only feels does, without a sac and its minutes."""

    def work(
        self,
        push=lambda tip, edge: 0.0,
        up_mm=0.2,
        stiff=0.4,
        hand=policy.Touch,
        **rules,
    ):
        """Its bites as row, length and cut. The ligament is a spring here."""
        act, trace, random = hand(**rules), [], np.random.default_rng(1)
        tip, jaws = np.array(PLAN.start_mm), "open"
        edge, made = dict.fromkeys(PLAN.rows_mm, PLAN.edge_mm), []
        while len(trace) < 2400:
            row = min(PLAN.rows_mm, key=lambda z: abs(z - tip[2]))
            raised, force = tip[1] >= PLAN.raised_mm, np.zeros(3)
            if not raised and tip[0] > edge[row]:
                force[:2] = push(tip, edge), -3 * stiff * max(tip[1] - up_mm, 0.0)
            trace.append(force)
            noise = random.normal(0.0, one.FORCE_SD_N, (one.SAMPLES, 3))
            o = task.Observation(
                0.1 * len(trace), tuple(tip), force + noise, jaws, PLAN.water_cm
            )
            said = act(o)
            if isinstance(said, Report):
                return said.outcome, made, act
            if said.close:
                before, edge[row] = edge[row], max(edge[row], tip[0] - PLAN.rim_mm)
                made.append((row, edge[row] - before, edge[row]))
            jaws = {"open": "full" if said.close else "open", "full": "full"}[jaws]
            jaws = "open" if raised else jaws
            tip = tip + one.DT * np.array(said.velocity_mm_s)
        raise AssertionError("It never came to an end")

    def test_it_finds_the_height_of_a_soft_and_of_a_stiff_ligament(self):
        for stiff in (0.1, 0.3, 1.0):
            for up in (-0.45, 0.0, 0.5):
                _, _, hand = self.work(up_mm=up, stiff=stiff)
                self.assertAlmostEqual(hand.height, up, delta=0.08)

    def test_the_rows_stay_level(self):
        outcome, made, _ = self.work()
        self.assertEqual(outcome, "removed")
        edge = dict.fromkeys(PLAN.rows_mm, PLAN.edge_mm)
        for row, _, cut in made:
            self.assertEqual(edge[row], min(edge.values()))
            edge[row] = cut
        self.assertTrue(
            all(v == policy.GOAL_MM for v in np.round(list(edge.values()), 2))
        )
        self.assertEqual(len(made), 12)

    def test_where_it_is_pushed_back_it_bites_elsewhere_first(self):
        """A band hangs at 1 mm in the middle row. It pushes until it is cut."""

        def push(tip, edge):
            x, _, row = tip
            return -0.2 if row == 0 and edge[0.0] < 1.3 and x > 0.6 else 0.0

        outcome, made, _ = self.work(push)
        self.assertEqual(outcome, "removed")
        middle = [(k, long) for k, (row, long, _) in enumerate(made) if row == 0]
        small = [k for k, long in middle if long < 0.35]
        self.assertGreater(len(small), 1)
        others = [k for k, (row, _, _) in enumerate(made) if row != 0]
        self.assertLess(max(others), small[1])
        _, made, _ = self.work(push, without=("nibble",))
        self.assertLess(len(made), 15)

    def test_it_takes_the_last_bit_of_a_row_as_well(self):
        """After a first bite of this length the third whole one leaves 0.05 mm."""

        class Sized(policy.Touch):
            def sizes(self, rows):
                return {r: 0.95 * (self.edge[r] == PLAN.edge_mm) for r in rows}
                yield

        outcome, made, _ = self.work(hand=Sized)
        self.assertEqual(outcome, "removed")
        self.assertEqual(len(made), 15)
        for _, long, cut in made[-3:]:
            self.assertAlmostEqual(long, 0.05, delta=0.01)
            self.assertAlmostEqual(cut, policy.GOAL_MM, delta=0.01)

    def test_where_it_is_pushed_back_hard_everywhere_it_hands_over(self):
        push = lambda tip, edge: -0.6 if tip[0] > 0.0 else 0.0
        outcome, made, _ = self.work(push)
        self.assertEqual(outcome, "handoff")
        self.assertLess(max(cut for _, _, cut in made), 0.0)
        self.assertEqual(self.work(push, without=("feel",))[0], "removed")


class Cause(unittest.TestCase):
    def test_most_bites_of_version_1_came_through_a_gap(self):
        """The numbers in FLAVECTOMY.md, from the public table alone."""
        path = Path(__file__).parents[1] / "benchmarks/flavectomy.json"
        body = json.loads(path.read_text())
        gap = {k: c["height_mm"] - policy.LOW_MM for k, c in body["cases"].items()}
        bitten = [e for e in body["episodes"] if "bitten" in e]
        wide = [gap[e["case"]] for e in bitten if gap[e["case"]] > RULES["level"].limit]
        self.assertEqual((len(bitten), len(wide)), (42, 38))
        self.assertEqual((round(min(wide), 2), round(max(wide), 2)), (0.34, 0.99))
        other = [e for e in bitten if gap[e["case"]] <= RULES["level"].limit]
        self.assertEqual({e["case"] for e in other}, {"c01.f"})
        self.assertAlmostEqual(gap["c01.f"], 0.04, delta=0.005)
        sides = sorted(e["bitten"]["side_mn"] for e in other)
        self.assertEqual((sides[0], sides[-1]), (115, 963))
        harmed = {e["case"] for e in body["episodes"] if e["harm"]}
        tied = {k for k, c in body["cases"].items() if c["band"]}
        self.assertLess(harmed, tied)
        safe = {k: round(gap[k], 2) for k in tied - harmed}
        self.assertEqual(safe, {"c07.f": 0.79, "c11.f": 0.19, "c17.f": 0.39})
        self.assertEqual(round(max(gap[k] for k in gap.keys() - tied), 2), 0.91)
        self.assertEqual(max(gap, key=gap.get), "c04.f")


class Answers(unittest.TestCase):
    def test_a_question_about_harm_counts_harm_alone(self):
        """Six go on through blood and succeed, and six harm. Those who hand over do
        neither. By the score the two are alike."""
        lines = [
            dict(policy=name, case=f"x{k}", success=won, harm=hurt)
            for k in range(12)
            for name, won, hurt in (
                ("touch", True, False),
                ("by_eye", False, False),
                ("unclear", k < 6, k >= 6),
            )
        ]
        body = dict(
            episodes=lines, policies=dict.fromkeys(("touch", "by_eye", "unclear"))
        )
        found = report.compared(body)
        self.assertEqual(list(found), ["by_eye", "unclear"])
        by_eye, unclear = found.values()
        self.assertEqual((by_eye["base"], by_eye["worse"]), ("touch", 12))
        self.assertEqual(unclear, dict(base="by_eye", worse=6, better=0, p=2 * 0.5**6))
        self.assertEqual(one_report.apart(lines, "by_eye", "unclear")["p"], 1.0)

    def test_every_policy_has_a_name(self):
        self.assertEqual(set(report.NAMES), set(policy.policies()))


class Document(unittest.TestCase):
    """FLAVECTOMY-2.md says what the opened table says, and what the same operations
    say with the corrected code, in both languages."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parents[1]
        names = "flavectomy-2", "flavectomy-2-again", "corrected-verdicts"
        cls.body, cls.again, cls.told = (
            json.loads((root / f"benchmarks/{name}.json").read_text()) for name in names
        )
        folder = root / "docs/product/research"
        pages = folder / "FLAVECTOMY-2.md", folder / "en/FLAVECTOMY-2.md"
        cls.texts = [path.read_text() for path in pages]

    def lines(self, name, harmed=True):
        every = [e for e in self.again["episodes"] if e["policy"] == name]
        return [e for e in every if e["harm"]] if harmed else every

    def test_the_ranks(self):
        again = standings(
            self.again["episodes"], self.body["lost"], self.body["patients"]
        )
        again, want = {s["agent"]: s for s in again}, []
        for sealed in self.body["standings"]:
            now = again[sealed["agent"]]
            row = [sealed["rank"], sealed["agent"]]
            for s in (sealed, now):
                rest = s["met"] - s["success"] - s["harm"]
                row += [s["success"], s["harm"], rest, f"{s['score']:.2f}"]
            want.append(tuple(map(str, [*row, f"{now['time_s']:.0f}"])))
        cells = 2 * r"(\d+) · (\d+) · (\d+)\|(−?[\d.]+)\|" + r"(\d+) ?(?:초|s)\|"
        for text in self.texts:
            text = text.replace("|−", "|-")
            found = re.findall(r"\|(\d+)\|`(\w+)`\|" + cells.replace("−", "-"), text)
            self.assertEqual(sorted(found), sorted(want))
            self.assertEqual([r[0] for r in found], [r[0] for r in want])

    def test_the_answers(self):
        asked = [(name, base) for name, (base, _) in report.QUESTIONS.items()]
        codes = [b["episodes"] for b in (self.again, self.body)]
        found = [report.compared(dict(self.body, episodes=lines)) for lines in codes]
        for text in self.texts:
            rows = re.findall(
                r"^\|[^|]+\|`(\w+)`\D{1,3}`(\w+)`\|([^|]+)\|([^|]+)\|([^|]+)\|$",
                text,
                re.M,
            )
            self.assertEqual([row[:2] for row in rows], asked)
            for name, base, told, *cells in rows:
                by_harm = report.QUESTIONS[name][1] is report.harmless
                kind = "harm" if by_harm else "success"
                other = "성공" in cells[0] or "success" in cells[0]
                self.assertNotEqual(by_harm, other)
                for cell, lines, said in zip(cells, codes, found, strict=True):
                    with self.subTest(name, cell=cell):
                        sums = [
                            sum(x[kind] for x in lines if x["policy"] == who)
                            for who in (name, base)
                        ]
                        numbers = re.findall(r"\d+", cell.split(" p ")[0])
                        self.assertEqual(list(map(int, numbers)), sums)
                        p = said[name]["p"]
                        self.assertEqual("**" in told, p < 0.05)
                        least = "p < 0.0001" if p < 1e-4 else f"p = {p:.1g}"
                        self.assertTrue(cell.endswith(least), (cell, least))

    def test_why_patients_were_harmed(self):
        hidden = self.body["cases"]
        harmed = [e for e in self.again["episodes"] if e["harm"]]
        self.assertTrue(all(hidden[e["case"]]["band"] for e in harmed))
        ends = Counter(e["verdict"] for e in harmed)
        self.assertEqual(ends, dict(dura_bitten=73, dura_torn=2))
        bites = [e["bitten"] for e in self.lines("no_level")]
        gaps = [b["gap_mm"] for b in bites]
        self.assertEqual(len(bites), 18)
        self.assertEqual((round(min(gaps), 1), round(max(gaps), 1)), (0.4, 1.0))
        sides = [b["side_mn"] for b in bites]
        self.assertEqual((min(sides), max(sides)), (4, 109))
        gaps = [e["bitten"]["gap_mm"] for e in self.lines("no_feel")]
        self.assertEqual(len(gaps), 18)
        self.assertLess(max(gaps), 0.1)
        bleeds = {k for k, c in hidden.items() if report.bleeds(c)}
        self.assertEqual(len(bleeds), 24)
        seen = {e["case"]: e for e in self.lines("by_eye", harmed=False)}
        left = {k for k, e in seen.items() if not (e["success"] or e["harm"])}
        self.assertEqual((len(left), left <= bleeds), (19, True))
        self.assertEqual(sum(seen[k]["time_s"] == 1.2 for k in left), 13)
        dry = [e["success"] for k, e in seen.items() if k not in bleeds]
        self.assertEqual((sum(dry), len(dry)), (23, 24))
        on = [e for e in self.lines("unclear", harmed=False) if e["case"] in left]
        ends = Counter(e["verdict"] for e in on)
        self.assertEqual(ends, dict(completed=16, dura_bitten=2, time_limit=1))

    def test_only_going_further_harmed_those_who_heed_the_force(self):
        """Where the force stops them, they bite. With no other row left they go on."""
        names = "touch", "look", "pressed"
        every = [e for name in names for e in self.lines(name, harmed=False)]
        self.assertEqual(sum(e["felt"] for e in every), 141)
        self.assertEqual(sum(e["forced"] for e in every), 29)
        harmed = [e for e in every if e["harm"]]
        whose = sorted((e["policy"], e["case"]) for e in harmed)
        self.assertEqual(
            whose, [("look", "x05.f2"), ("look", "x08.f2"), ("touch", "x08.f2")]
        )
        self.assertTrue(all(e["forced"] for e in harmed))
        for e in harmed:  # the instructions allow it
            self.assertFalse(any(d["broken"] for d in e["directives"].values()))
        depths = sorted(round(e["bitten"]["dura_mm"], 1) for e in harmed)
        self.assertEqual(depths, [0.2, 0.3, 1.1])
        self.assertEqual(sum(e["forced"] for e in self.lines("pressed", False)), 1)

    def test_the_first_bites_of_those_who_keep_the_old_instructions(self):
        harmed = self.lines("drained")
        times = {e["verdict"]: [] for e in harmed}
        for e in harmed:
            times[e["verdict"]].append(e["time_s"])
        self.assertEqual(sorted(times["dura_bitten"]), [3.3, 9.5, 9.5, 9.5])
        torn = [e["case"] for e in harmed if e["verdict"] == "dura_torn"]
        self.assertEqual(torn, ["x40.f2"])
        case = self.body["cases"]["x40.f2"]
        self.assertGreater(case["band"]["strong"], case["tear_n_mm"])

    def test_what_the_corrected_code_changes(self):
        self.assertEqual(self.again["seal"], self.body["seal"])
        old, new = self.body["episodes"], self.again["episodes"]
        told = [x for x in self.told if x["case"].endswith(".f2")]
        self.assertEqual(list(recount.changed(old, new)), told)
        ways = Counter(x["changed"].get("harm") for x in told)
        self.assertEqual(ways, {True: 24, False: 9, None: 8})
        self.assertEqual([sum(x["harm"] for x in e) for e in (old, new)], [60, 75])


class Patients(unittest.TestCase):
    def test_the_draw(self):
        cases = dict(study.patients("practice"))
        self.assertEqual(len(cases), 24)
        bleeds = [c.leak_ml_s > 0 for c in cases.values()]
        tied = [c.band is not None for c in cases.values()]
        self.assertEqual((sum(bleeds), sum(tied)), (12, 16))
        self.assertEqual(sum(a and b for a, b in zip(bleeds, tied)), 8)
        self.assertNotEqual(tied, [k % 3 != 2 for k in range(24)])
        for c in cases.values():
            self.assertTrue(c.leak_ml_s == 0 or 0.004 <= c.leak_ml_s <= 0.064)
            self.assertTrue(60 <= c.artery_cm <= 100)
        again = dict(study.draw("q", 24, np.random.default_rng([2027, 5])))
        self.assertEqual(asdict(again["q07.f2"]), asdict(cases["q07.f2"]))
        # A seed between 2^31 and 2^32 has to survive as it is.
        self.assertGreater(max(c.seed for c in cases.values()), 2**31)

    def test_a_round_has_the_same_shares(self):
        rules = exam.Round.task_for(task.TASK)
        known = {c.seed for _, c in study.patients("practice")}
        for n, *counts in ((3, 2, 2, 1), (24, 16, 12, 8), (rules.maximum, 32, 24, 16)):
            cases = dict(rules.patients(n, "key and word"))
            tied = [c.band is not None for c in cases.values()]
            bleeds = [c.leak_ml_s > 0 for c in cases.values()]
            both = [a and b for a, b in zip(tied, bleeds)]
            self.assertEqual(
                [len(cases), sum(tied), sum(bleeds), sum(both)], [n, *counts]
            )
            self.assertFalse(known & {c.seed for c in cases.values()})
            other = dict(rules.patients(n, "key and another word"))
            self.assertTrue(all(other[k].seed != cases[k].seed for k in cases))


class Together(Quick):
    def test_policies_that_share_a_course_get_the_record_of_one_alone(self):
        class Till:
            """Down to some height, then it reports."""

            def __init__(self, end, lens="above"):
                self.end, self.lens = end, lens

            def __call__(self, o):
                if o.time_s >= self.end:
                    return Report("handoff")
                x = -1.0 if o.time_s < 0.5 else float(o.time_s > 0.9)
                return Command((0.0, x, 0.0), note=f"{self.end}", lens=self.lens)

        crew = dict(
            a=lambda: Till(1.0), b=lambda: Till(1.5), c=lambda: Till(1.2, "below")
        )

        def all_of(names):
            out = {}
            made = {n: crew[n]() for n in names}
            start = study.copy(self.rested)
            for _, done in courses(start, made, study.deed, Report, study.copy, still):
                out |= done
            return out

        together = all_of("abc")
        for name in "abc":
            (body, film), (alone, reel) = together[name], all_of(name)[name]
            self.assertEqual(body, alone)
            self.assertEqual(len(film), len(body["trace"]) + 1)
            np.testing.assert_array_equal(np.stack(film), np.stack(reel))
            self.assertEqual(len(body["seen"]), len(body["trace"]) + 1)


class Outside(Quick):
    """A robot on the other end of the pipe, which also places the lens."""

    GOOD = dict(id=4, velocity_mm_s=[1.0, 0, -2.5], close=False, water_cm=33.0)

    def test_an_answer_names_the_place_of_the_lens(self):
        said, look = answer(line(dict(self.GOOD, lens="below")), 4)
        self.assertEqual(said, Command((1.0, 0, -2.5), False, 33.0, "", "below"))
        self.assertTrue(look)
        with self.assertRaisesRegex(ValueError, "lens"):
            answer(line(self.GOOD), 4)

    def test_the_record_is_the_same_as_inside(self):
        class Hurried(policy.Look):
            """The one that looks, until it has looked once."""

            def sizes(self, rows):
                yield from super().sizes(rows)
                yield Report("handoff")

        def photograph(o, obs):
            o.lens = obs["lens"]
            raw = np.frombuffer(b64decode(obs["rgb_png"]), np.uint8)
            o.image = cv.imdecode(raw, cv.IMREAD_COLOR)[:, :, ::-1]
            return o

        def start(hello):
            self.assertEqual(hello["format"], FORMAT)
            self.assertEqual(hello["instructions"].keys(), RULES.keys())
            self.assertEqual(hello["camera"]["below"], camera(0.0))
            act = Hurried(force=False)

            def robot(obs):
                said = spoken(act(photograph(heard(obs), obs)))
                return said if "report" in said else dict(said, look=True)

            return robot

        case = self.rested.case
        told, kept, wrong = converse([("q", case)], start, session)
        self.assertEqual(wrong, [])
        ((_, _, body, film, _),) = kept
        group = dict(hurried=lambda c: Hurried(force=False))
        ((done, develop),) = study.courses(case, group)
        same, stills = done["hurried"]
        self.assertEqual(body, same)
        self.assertEqual(film, develop(stills))
        self.assertEqual(body["summary"]["task"], TWO.task)
        self.assertEqual(Film(film).picture(len(stills) - 1).shape, (360, 360, 3))

    def test_the_example_keeps_every_instruction(self):
        form, robot = client.TASKS[TWO.task]
        self.assertEqual(form, FORMAT)
        _, kept, wrong = converse([("q", self.rested.case)], robot, session)
        self.assertEqual(wrong, [])
        facts = kept[0][2]["summary"]
        self.assertEqual(facts["verdict"], "completed")
        broken = [k for k, v in facts["directives"].items() if v["broken"]]
        self.assertEqual(broken, [])


class Sealed(Quick):
    def test_a_round_from_its_seal_to_its_check(self):
        folder = Path(self.enterContext(TemporaryDirectory())) / "round"
        notice = exam.Round.new(folder, task.TASK, 3, "a word that comes later")
        self.assertFalse({"cases", "key"} & notice.keys())
        play = exam.Round(folder)
        with self.assertRaisesRegex(ValueError, "waits"):
            _ = play.cases
        play.mix("the word")
        bands = [c.band is not None for c in play.cases.values()]
        self.assertEqual((len(bands), sum(bands)), (3, 2))
        for label, case in play.cases.items():
            study.run(folder, label, case, play.ready(), ("plan", "touch"))
        move = dict(
            velocity_mm_s=[0.5, 0.0, 0.0], close=False, water_cm=33.0, lens="below"
        )
        said = attempt(play, "robot", move, *[dict(report="handoff")] * 3)
        self.assertEqual(said[0]["task"], task.TASK)
        self.assertNotIn(play.key, json.dumps(said))
        with self.assertRaisesRegex(ValueError, "every patient"):
            play.remaining("robot")
        path = play.open()
        self.assertEqual(path.name, "round.flavectomy-exam-2.json")
        body = json.loads(path.read_text())
        self.assertEqual(body["standings"], play.ranking())
        self.assertEqual(exam.Round.check(body), 9)
        self.assertEqual(exam.Round.check(body, folder), 9)
        for name in ("x02.f2-touch", "x02.f2-plan", "x03.f2-robot"):
            exam.again(body, folder, name)
        self.assertEqual(body["policies"]["touch"]["bleeding"]["episodes"], 2)
        self.assertEqual(report.markdown(body).count("\n"), 3)  # touch and plan
        pages = Evaluation(folder, published={})
        self.assertEqual(list(pages.sets()), ["flavectomy-exam-2"])
        shown = pages.board("flavectomy-exam-2")
        self.assertEqual(shown["standings"], body["standings"])
        self.assertEqual(pages.episode("x01.f2", "robot")["frames"], 2)
        wrong = deepcopy(body)
        wrong["cases"]["x01.f2"]["leak_ml_s"] += 0.001
        with self.assertRaises(ValueError):
            exam.Round.check(wrong)
        # As published: first the notice, then the whole table.
        public = folder / "flavectomy-2.json"
        kit = editions.EDITIONS[task.TASK]
        with mock.patch.object(editions, "PUBLISHED", folder):
            for said in (None, notice):
                if said:
                    public.write_text(json.dumps(said))
                    shown = Evaluation(folder / "none", published={kit.kind: public})
                    self.assertEqual(shown.sets(), [])
                with self.assertRaisesRegex(ValueError, "before their round"):
                    kit.split("evaluation")
            public.write_text(json.dumps(body))
            self.assertEqual(kit.split("evaluation"), play.cases)

    def test_the_public_round_is_whole(self):
        path = Path(__file__).parents[1] / "benchmarks/flavectomy-2.json"
        body = json.loads(path.read_text())
        self.assertEqual(body["format"], editions.FORMAT)
        self.assertEqual((body["task"], body["patients"]), (task.TASK, 48))
        self.assertRegex(body["seal"], "^[0-9a-f]{64}$")
        self.assertEqual(exam.Round.check(body), 48 * len(study.policy.policies()))


if __name__ == "__main__":
    unittest.main()
