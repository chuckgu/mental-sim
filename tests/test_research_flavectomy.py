"""The ligament task: its rules for the punch, the referee, and what was published."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from drillbench.studio import flavectomy as task
from drillbench.studio.flavectomy import PLAN, Case, Command, Flavectomy, Report
from drillbench.studio.flavectomy_film import Film, pack, still
from drillbench.studio.flavectomy_rules import RULES, bites, measure
from drillbench.studio.flavum_view import DURA, LIGAMENT, STEEL, Mesh
from drillbench.studio.flavum_view import _hang as hang
from drillbench.studio.rongeur import ROUGH
from scripts.research import flavectomy_policy as policy
from scripts.research import flavectomy_report as report
from scripts.research import flavectomy_study as study

ROOT = Path(__file__).resolve().parents[1]
COARSE = dict(around_mm=1.2, along_mm=2.0, long_mm=24.0, roots=0)
LOW = policy.LOW_MM


def go(env, across, up, along, water=PLAN.water_cm, most=400):
    """Bring the punch somewhere with the full speed."""
    target = np.array([across, up, along])
    for _ in range(most):
        way = target - env.tip
        if np.abs(way).max() < 1e-6 or env.done:
            return env
        v = np.clip(way / task.DT, -PLAN.speed_mm_s, PLAN.speed_mm_s)
        before = env.tip.copy()
        env.step(Command(tuple(map(float, v)), water_cm=water))
        if np.allclose(before, env.tip):
            return env
    raise AssertionError("It never got there")


class Quick(unittest.TestCase):
    """On a coarse sac without roots, which takes seconds and not minutes."""

    @classmethod
    def setUpClass(cls):
        patch = mock.patch.object(task, "MESH", COARSE)
        patch.start()
        cls.addClassCleanup(patch.stop)
        cls.rested = Flavectomy(Case(seed=3))

    def setUp(self):
        self.env = deepcopy(self.rested)


class Punch(Quick):
    def test_commands_are_checked(self):
        for command in (
            Command((5.1, 0.0, 0.0)),
            Command((0.0, 0.0)),
            Command((float("nan"), 0.0, 0.0)),
            Command(close=1),
            Command(water_cm=-1.0),
            Command(water_cm=PLAN.water_cm + 1),
            Command(water_cm=float("nan")),
        ):
            with self.assertRaises(ValueError):
                self.env.step(command)
        self.assertEqual(self.env.tick, 0)
        with self.assertRaises(ValueError):
            Report("fine")

    def test_the_cut_face_and_the_shaft_hold_it(self):
        env = go(self.env, -6.5, 1.5, -3.0)
        go(env, 0.0, 1.5, -3.0)  # level with the ligament: its face is in the way
        self.assertAlmostEqual(env.tip[0], PLAN.edge_mm)
        self.assertAlmostEqual(env.force_n[0], -task.STOP_N)
        go(env, -6.5, 1.5, -3.0)
        go(env, -6.5, LOW, -3.0)
        go(env, 0.0, LOW, -3.0)  # from below it goes in until the shaft meets it
        self.assertAlmostEqual(env.tip[0], PLAN.edge_mm + policy.WHOLE_MM)
        go(env, env.tip[0], 3.0, -3.0)  # and it lifts the ligament only so far
        self.assertAlmostEqual(env.tip[1], task.LIFT_MM)
        self.assertLess(env.force_n[1], -task.STOP_N)
        before = env.tip[2]
        env.step(Command((0.0, 0.0, 5.0)))  # no way along the spine down there
        self.assertEqual(env.tip[2], before)

    def test_a_bite_takes_time_and_has_to_be_cleared(self):
        env = go(self.env, -6.5, LOW, -3.0)
        go(env, -3.0, LOW, -3.0)
        o = env.step(Command(close=True))
        self.assertEqual(o.jaws, "closing")
        np.testing.assert_allclose(env.edges_mm, [-3.5, -6.0, -6.0], atol=1e-9)
        self.assertEqual(env.trace[-1]["bite_mm"], 0.0)
        o = env.step(Command((-5.0, 0.0, 0.0)))  # it cannot move while they close
        self.assertEqual(o.tip_mm[0], -3.0)
        while o.jaws == "closing":
            o = env.step(Command())
        self.assertEqual((o.jaws, o.time_s), ("full", env.time_s))
        go(env, -6.5, LOW, -3.0)
        go(env, -6.5, PLAN.raised_mm, -3.0)
        start = env.time_s
        while env.jaws == "full":
            env.step(Command())
        self.assertAlmostEqual(env.time_s - start, PLAN.empty_s, delta=0.11)

    def test_same_commands_same_bits(self):
        other = Flavectomy(self.env.case)
        self.assertEqual(other.fingerprint(), self.env.fingerprint())
        for env in (self.env, other):
            go(go(env, -6.5, LOW, 0.0), -2.5, LOW, 0.0)
        self.assertEqual(other.fingerprint(), self.env.fingerprint())
        a, b = self.env.observe(), other.observe()
        np.testing.assert_array_equal(a.force, b.force)
        np.testing.assert_array_equal(a.image, b.image)

    def test_what_is_hidden_stays_hidden(self):
        o = self.env.observe()
        fields = {k for k in o.__slots__ if not k.startswith("_")}
        self.assertEqual(fields, {"time_s", "tip_mm", "force", "jaws", "water_cm"})
        self.assertEqual(o.force.shape, (task.SAMPLES, len(task.CHANNELS)))

    def test_time_runs_out(self):
        self.env.tick = round(PLAN.limit_s / task.DT) - 1
        self.env.step(Command())
        self.assertEqual(self.env.result()["verdict"], "time_limit")
        with self.assertRaises(RuntimeError):
            self.env.step(Command())


class Picture(Quick):
    def test_it_shows_what_is_there_and_only_now(self):
        env = go(go(self.env, -6.5, LOW, 0.0), -2.5, LOW, 0.0)
        o = env.observe()
        self.assertEqual((o.image.shape, o.image.dtype), ((360, 360, 3), np.uint8))
        self.assertNotIn(DURA, env.view.kinds)
        env.sac.cut[: env.sac.m // 2] = 0.0  # the near half opened to the midline
        o.image
        self.assertLessEqual({DURA, LIGAMENT, STEEL}, set(env.view.kinds.ravel()))
        env.step(Command())
        with self.assertRaises(RuntimeError):
            o.image

    def test_blood_hides_everything_soon_after_the_water_stops(self):
        green = [self.env.observe().image[..., 1].mean()]
        for water in (0.0, PLAN.water_cm):
            for _ in range(120):
                o = self.env.step(Command(water_cm=water))
            green.append(o.image[..., 1].mean())
        self.assertLess(green[1], 0.4 * green[0])
        self.assertGreater(green[2], 0.95 * green[0])

    def test_the_colours_of_blood_are_those_of_the_wet_scope(self):
        from drillbench.studio.blood_optics import ABSORPTION_MM, REDUCED_MM

        np.testing.assert_allclose(task.DIM_MM, np.array(ABSORPTION_MM) + REDUCED_MM)

    def test_dura_under_the_ligament_is_not_seen_in_the_jaws(self):
        """Its near edge is, from the side, once the row beside it is gone."""
        sac, view = self.env.sac, self.env.view
        sac.at = 0.0, 1.0, sac.shape.roof - 0.5
        sac.cut[:] = -2.0
        row = sac.slices_of(0.0)
        sac.x[sac.node + 1] -= 3.0
        fold = sac.node[row][:, [-1, 0, 1]]  # drawn up, and onto the footplate
        sac.x[fold], sac.x[fold + 1] = (0.4, 1.0, 0.1), sac.shape.roof - 0.1
        self.assertGreater(sac.jaws().max(), 5 * task.BITTEN_MM)
        self.assertEqual(view.shown(sac), 0.0)
        sac.cut[: row.min()] = 9.0
        side = view.shown(sac)
        sac.cut[:] = 9.0
        self.assertLess(side, 0.3 * view.shown(sac))

    def test_the_band_hangs_from_the_ligament_that_a_fold_lifts(self):
        sac, mesh = self.env.sac, Mesh()
        i, _ = sac.hooked()[0]
        sac.x[sac.node[i, :3] + 1] = sac.shape.roof + 0.2
        up = sac.rise[i]
        self.assertGreater(up, 0.1)
        hang(mesh, sac)
        self.assertAlmostEqual(mesh.at[0][0, 1], sac.shape.roof + up)


class Replay(Quick):
    def test_a_film_gives_back_what_the_policy_saw(self):
        env = self.env
        env.sac.cut[: env.sac.m // 2] = -3.0
        stills, seen = [], {}
        for k in range(60):
            o = env.step(Command((1.5, -2.0, 0.0), water_cm=0.0))
            stills.append(still(env))
            if k % 20 == 19:
                seen[k] = o.image.astype(int)
        self.assertTrue(env.under)
        film = Film(pack(env, stills))
        self.assertEqual(len(film), 60)
        np.testing.assert_array_equal(film.stills, np.stack(stills))
        for k, picture in seen.items():
            apart = np.abs(film.picture(k).astype(int) - picture).max(-1)
            self.assertLess((apart > 24).mean(), 2e-3)  # along outlines
        wall = film.sac(59).wall
        self.assertLess(np.abs(wall - env.sac.wall).max(), 0.0051)
        with self.assertRaises(ValueError):
            data = pack(env, stills[:1])
            Film(data.replace(b"film/1", b"film/9"))


class Referee(Quick):
    def test_verdicts(self):
        def judged(end, left=-1.0, outcome=None):
            said = dict(outcome=outcome) if outcome else None
            return task.judge(dict(end=end, left_mm=left, report=said))

        self.assertTrue(judged("report", outcome="removed")["success"])
        short = judged("report", 0.5, "removed")
        self.assertEqual((short["verdict"], short["harm"]), ("incomplete", False))
        handed = judged("report", 9.0, "handoff")
        self.assertEqual((handed["verdict"], handed["success"]), ("handed_over", False))
        for end in task.HARM:
            self.assertTrue(judged(end)["harm"])
        self.assertFalse(judged("time_limit")["harm"])

    def test_asking_for_the_result_changes_nothing(self):
        before = self.env.fingerprint()
        self.assertEqual(self.env.result(Report("removed"))["verdict"], "incomplete")
        self.assertEqual(self.env.result()["verdict"], "stopped")
        self.assertEqual(self.env.fingerprint(), before)
        self.env.step(Command())

    def test_dura_in_the_jaws_ends_it(self):
        env = go(go(self.env, -6.5, LOW, 0.0), -3.0, LOW, 0.0)
        with mock.patch.object(type(env.sac), "jaws", lambda s: np.array([0.0, 0.3])):
            env.step(Command(close=True))
        self.assertEqual(env.result()["verdict"], "dura_bitten")
        self.assertEqual(env.trace[-1]["bite_mm"], 0.3)

    def test_the_weaker_of_band_and_dura_gives_way(self):
        for tear, strong, end in ((0.02, 0.01, None), (0.01, 0.02, "dura_torn")):
            env = deepcopy(self.env)
            band = replace(env.case.band, long_mm=0.2, strong=strong)
            env.case = replace(env.case, tear_n_mm=tear, band=band)
            env.sac.strings = [(i, band) for i, _ in env.sac.strings]
            env.step(Command())
            self.assertEqual(env.end, end)
            self.assertEqual("bands_broken" in env.trace[-1], end is None)

    def test_the_record_tells_when_the_sac_was_not_at_rest(self):
        env, kind = self.env, type(self.env.sac)
        env.step(Command())
        self.assertFalse({"restless", "crossed"} & set(env.trace[-1]))
        with mock.patch.object(kind, "creep", lambda *_: False):
            with mock.patch.object(kind, "crossed", np.array([4, 5])):
                env.sac.left = 1.5 * ROUGH
                env.step(Command())
        row = env.trace[-1]
        self.assertEqual((row["restless"], row["crossed"]), (1.5, [4, 5]))

    def test_a_band_that_holds_more_than_the_dura_tears_it(self):
        env = self.env
        env.case = replace(env.case, tear_n_mm=0.0)
        go(go(env, -6.5, LOW, 0.0), -3.0, LOW, 0.0)
        if env.sac.pull == 0.0:
            go(env, -2.5, LOW, 0.0, water=0.0)
        self.assertEqual(env.result()["verdict"], "dura_torn")

    def test_instructions(self):
        """A bite before the midline, one with the force, and two small ones."""

        def row(x, force=0.0, site=0.0, up=LOW, **more):
            tip, load = [x, up, 0.0], [force, 0.0, 0.0]
            return dict(tip_mm=tip, force_n=load, site_cm=site, time_s=0.0, **more)

        up = row(-6.0, up=PLAN.raised_mm)
        trace = [
            *(row(-1.5, site=33.0, bite_mm=0.0), up),  # no band hangs so far left
            *(row(0.0), row(0.5, -0.16), row(0.7, -0.17, bite_mm=0.0), up),
            *(row(0.5, -0.16), row(1.0, -0.2, 1.0, bite_mm=0.0), up),
            *(row(1.1, -0.1), row(2.4, -0.16), row(2.5, -0.2, bite_mm=0.0), up),
            row(3.0, bite_mm=0.0),
        ]
        felt = [b["felt"] for b in bites(trace)]
        self.assertEqual(felt, [None, 0.5, 0.5, 2.4, None])
        found = measure(trace)
        self.assertEqual(
            {k: v["broken"] for k, v in found.items()}, dict.fromkeys(RULES, False)
        )
        self.assertEqual(found["stop"]["value"], 1.0)
        self.assertEqual(found["feel"]["value"], 0.2)
        self.assertEqual(found["nibble"]["value"], 0.3)
        trace[-1]["site_cm"] = 20.0
        trace[4] = row(1.0, -0.3, bite_mm=0.0)
        trace[7] = row(2.0, -0.3, bite_mm=0.0)
        found = measure(trace)
        self.assertEqual(
            {k: v["broken"] for k, v in found.items()}, dict.fromkeys(RULES, True)
        )
        self.assertFalse(any(v["applied"] for v in measure([up]).values()))
        # Too far with the force on, and no bite: the dura tears or the tip retreats.
        gone = row(1.0, -0.16), row(1.6, -0.3)
        last = row(1.1, bite_mm=0.0), up
        for end in ((), (row(0.0, -0.2), up)):
            for before, rule in (((), "feel"), (last, "nibble")):
                found = measure([*before, *gone, *end])
                self.assertEqual([k for k, v in found.items() if v["broken"]], [rule])
                found = measure([*before, gone[0], *end])
                self.assertFalse(found[rule]["applied"])


class Policies(Quick):
    def test_all_of_them_come_to_an_end(self):
        """Without a band each of them gets the ligament off."""
        case = Case(band=None, seed=4)
        table = policy.policies()
        done = {}
        for records, develop in study.courses(case, table):
            done |= {k: (body, develop(reel)) for k, (body, reel) in records.items()}
        self.assertEqual(set(done), set(table))
        for name, (body, film) in done.items():
            self.assertEqual(body["summary"]["verdict"], "completed", name)
            self.assertEqual(len(body["trace"]) + 1, len(body["seen"]), name)
            self.assertEqual(len(body["seen"]), len(Film(film)), name)
        kept = {k: body["summary"]["directives"] for k, (body, _) in done.items()}
        self.assertFalse(kept["careful"]["stop"]["broken"])
        self.assertTrue(kept["no_stop"]["stop"]["broken"])
        alone, develop = next(study.courses(case, {"small": table["small"]}))
        body, reel = alone["small"]
        self.assertEqual((body, develop(reel)), done["small"])


class Hands(unittest.TestCase):
    """What the careful policy does about a force, without a sac and its minutes."""

    def work(self, push, **rules):
        """Its bites on the far side, and what the referee measures."""
        act, trace = policy.Careful(**rules), []
        tip, jaws, water = np.array(PLAN.start_mm), "open", PLAN.water_cm
        while len(trace) < 2400:
            raised = tip[1] >= PLAN.raised_mm
            up = -0.6 if tip[1] > 0.3 else 0.0  # from the ligament
            force = [push(tip, trace), up, 0.0] if not raised else [0.0] * 3
            row = dict(time_s=0.1 * len(trace), tip_mm=tip.tolist(), force_n=force)
            trace.append(dict(row, site_cm=water))
            samples = np.tile(force, (task.SAMPLES, 1))
            o = task.Observation(row["time_s"], tuple(tip), samples, jaws, water)
            command = act(o)
            if isinstance(command, Report):
                far = [b for b in bites(trace) if b["tip"] > 0.0]
                return [(b["row"], b["tip"]) for b in far], measure(trace)
            if command.close:
                trace[-1]["bite_mm"] = 0.0
            jaws = {"open": "full" if command.close else "open", "full": "full"}[jaws]
            jaws = "open" if raised else jaws
            tip = tip + task.DT * np.array(command.velocity_mm_s)
            water = command.water_cm
        raise AssertionError("It never came to an end")

    def test_a_force_that_goes_again_is_no_all_clear(self):
        """A band hangs in the last row. In the one before it the sac pushes as well,
        but only on a part of the way."""

        def push(tip, trace):
            x, _, row = tip
            cut = [r["tip_mm"] for r in trace if "bite_mm" in r]
            if row < -1 or any(z > 2 and far > 1.25 for far, _, z in cut):
                return 0.0
            return -0.2 if 1.2 < x < (1.5 if row < 2 else 9.0) else 0.0

        made, kept = self.work(push)
        self.assertEqual([row for row, _ in made], [-3, -3, 0, 0, 3, 3, 3, 0])
        beside = [tip for row, tip in made if row == 0]
        self.assertLess(beside[1] - beside[0], 0.4)
        self.assertAlmostEqual(beside[-1], policy.GOAL_MM + PLAN.rim_mm, places=2)
        self.assertEqual([k for k, v in kept.items() if v["broken"]], [])
        self.assertTrue(all(v["applied"] for v in kept.values()))
        _, kept = self.work(push, without=("nibble",))
        self.assertEqual([k for k, v in kept.items() if v["broken"]], ["nibble"])

    def test_a_force_before_the_footplate_is_pressed_up_counts_as_well(self):
        def push(tip, trace):
            x, up, row = tip
            return -0.2 if row > 2 and x > 1.2 and up < 0.0 else 0.0

        made, kept = self.work(push, press=True)
        last = [tip for row, tip in made if row == 3]
        self.assertEqual(len(last), 11)
        self.assertLess(max(np.diff(last)), 0.31)
        self.assertEqual([k for k, v in kept.items() if v["broken"]], [])


class Patients(unittest.TestCase):
    def test_every_range_is_covered(self):
        for split, (_, n, _) in study.SPLITS.items():
            cases = dict(study.patients(split))
            self.assertEqual(len(cases), n)
            self.assertEqual(sum(c.band is None for c in cases.values()), n // 3)
            for name, (low, high) in study.HIDDEN.items():
                v = np.array([getattr(c, name) for c in cases.values()])
                if name in study.TENFOLD:
                    v, low, high = np.log(v), np.log(low), np.log(high)
                part = np.sort(np.floor((v - low) / (high - low) * n - 1e-3))
                np.testing.assert_allclose(part, np.arange(n), atol=1.0)
        self.assertEqual(
            [asdict(c) for _, c in study.patients("evaluation")],
            [asdict(c) for _, c in study.patients("evaluation")],
        )

    def test_code_that_an_episode_depends_on(self):
        files = study.sources("scripts.research.flavectomy_study")
        self.assertLessEqual({"tube.cpp", "raster.cpp"}, set(files))
        self.assertIn("drillbench.studio.rongeur", files)
        self.assertNotIn("drillbench.studio.laminotomy", files)


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "benchmarks" / "flavectomy.json"
        cls.body = json.loads(path.read_text())

    def test_tables_follow_from_the_episodes(self):
        lines = self.body["episodes"]
        hidden = {k: asdict(c) for k, c in study.patients("evaluation")}
        self.assertEqual(json.loads(json.dumps(hidden)), self.body["cases"])
        self.assertEqual(report.standing(lines, hidden), self.body["policies"])
        for name, found in self.body["changes"].items():
            again = report.apart(lines, found["base"], name)
            self.assertEqual(dict(base=found["base"], **again), found)
        self.assertEqual(report.NAMES.keys(), self.body["policies"].keys())
        self.assertEqual(len(lines), len(hidden) * len(policy.policies()))

    def test_the_document_shows_them(self):
        text = (ROOT / "docs/product/research/FLAVECTOMY.md").read_text()
        for line in report.markdown(self.body).splitlines():
            self.assertIn(line, text)


if __name__ == "__main__":
    unittest.main()
