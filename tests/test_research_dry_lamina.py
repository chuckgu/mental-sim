"""The CT practice runner uses public data, a noisy CT and the same CPU cutter."""

from contextlib import chdir, redirect_stdout
from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from drillbench.studio import cli, dry, dry_lamina as ct, dry_stream as wire
from drillbench.studio import laminotomy_four as four
from examples.research.dry import Wrist
from scripts.research import (
    dry_lamina_check as check,
    dry_shapes,
)
from scripts.research import laminotomy_sight as sight


class Sites(unittest.TestCase):
    def test_listing_is_independent_of_the_callers_directory(self):
        with (
            TemporaryDirectory() as folder,
            chdir(folder),
            redirect_stdout(io.StringIO()) as out,
        ):
            wire.run(cli.parser().parse_args(["dry", "--laminae"]))
            listing = json.loads(out.getvalue())
            self.assertEqual(Path.cwd(), Path(folder))
        sites = listing["laminae"]
        self.assertEqual(len(sites), 42)
        self.assertEqual({s[4:6] for s in sites}, {"L3", "L4", "L5"})
        self.assertEqual(
            {s[:3] for s in sites}, {"004", "005", "008", "031", "033", "034", "056"}
        )
        self.assertIn("034-L4-L", sites)
        self.assertIn("VerSe 2020", listing["source"]["source"])
        self.assertEqual(listing["license"], "CC BY-SA 4.0")
        for bad in ["111-L4-L", "034-L2-L", "unknown"]:
            with self.assertRaises(ValueError):
                ct.draw(wire.patients(), bad, None)

    def test_train_blocks_reproduce_the_same_public_patient_and_bound_each_error(self):
        cases = wire.patients(train=84)
        drawn = ct.draw(cases, None, 84)
        for group in (drawn[:42], drawn[42:]):
            self.assertEqual({case.place.site for _, case in group}, set(ct.catalog()))
        self.assertEqual([(label, s.condition) for label, s in drawn], cases)
        last = drawn[-1][0]
        self.assertEqual(ct.draw(wire.patients(84, [last]), None, 84), drawn[-1:])
        errors = np.array(
            [
                [
                    s.reading.thickness_mm - s.place.thickness_mm,
                    s.reading.along_deg - s.place.along_deg,
                    s.reading.across_deg - s.place.across_deg,
                ]
                for _, s in drawn
            ]
        )
        self.assertTrue(np.all(np.abs(errors) <= (0.5, 5.0, 5.0)))
        self.assertTrue(
            (errors.min(axis=0) < 0).all() and (errors.max(axis=0) > 0).all()
        )
        self.assertFalse(np.array_equal(errors[:, 1], errors[:, 2]))
        fixed = ct.draw(cases[:3], "034-L4-L", 84)
        self.assertEqual({s.place.site for _, s in fixed}, {"034-L4-L"})
        self.assertEqual(len({s.reading for _, s in fixed}), 3)

    def test_default_lens_is_opposite_the_thin_end_of_each_reported_ct(self):
        # Change the reading on a single true plane, including an exact tie.
        [(name, s)] = ct.draw(wire.patients(), "034-L4-L", None)
        samples = [
            (name, replace(s, reading=replace(s.reading, along_deg=tilt)))
            for tilt in (3.0, -3.0, 0.0)
        ]
        parser = cli.parser()
        for who in ("wary", "peek", "tilted", "follow"):
            for override in (None, "head", "tail"):
                args = ["dry", "--policy", who, "--lamina", "034-L4-L"]
                if override:
                    args.extend(("--lens", override))
                with (
                    self.subTest(who=who, override=override),
                    patch.object(ct, "draw", return_value=samples),
                    patch.object(ct, "Lamina") as make,
                    redirect_stdout(io.StringIO()),
                ):
                    make.return_value.done = True
                    make.return_value.position = "tail"
                    make.return_value.result.return_value = {}
                    wire.run(parser.parse_args(args))
                    expected = [override or "tail"] * len(samples)
                    if override is None and who in ("wary", "peek"):
                        expected[1] = "head"
                    self.assertEqual(
                        [c.kwargs["lens"] for c in make.call_args_list], expected
                    )

    def test_no_implicit_change_to_flat_or_unsupported_modes(self):
        for flags in (
            ["--lens", "head"],
            ["--policy", "peek"],
            ["--laminae", "--stdio"],
            ["--policy", "feel", "--lamina", "034-L4-L"],
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                wire.run(cli.parser().parse_args(["dry", *flags]))


class Geometry(unittest.TestCase):
    def test_contact_is_normal_to_the_inner_face_and_stops_even_at_zero_rpm(self):
        site = ct.catalog()["034-L4-L"]
        for tissue, gap in (("ligament", 1.6), ("dura", 0.6)):
            env = object.__new__(ct.Lamina)
            env.sample = site.sample()
            env.normal = env.sample.normals[1]
            env._case = SimpleNamespace(below=tissue)
            # Independent construction from the plane and its unit normal.
            x, y = 0.25, 1.25
            floor = env.sample.heights(x, y)[1]
            depths = np.array([gap - 0.01, gap + 0.01, gap + 0.4])
            s = np.zeros(
                3,
                dtype=[
                    ("tip_mm", float, (3,)),
                    ("rpm", float),
                    ("time_s", float),
                    ("load_n", float),
                ],
            )
            s["tip_mm"] = (
                ct.TOP + [x, y, floor] + (ct.RADIUS - depths[:, None]) * env.normal
            )
            s["rpm"] = [80000, 0, 80000]
            s["time_s"] = [0.002, 0.004, 0.006]
            np.testing.assert_allclose(env.reach(s["tip_mm"] - ct.TOP), depths)
            env._watched = 0
            env._contact = env._deep_mm = None
            env.machine = SimpleNamespace(
                tape=SimpleNamespace(trial=SimpleNamespace(samples=s))
            )
            env._watch()
            self.assertEqual(env._contact, ("tissue_contact", 0.004, False, 0.0))
            self.assertAlmostEqual(env._deep_mm, gap - 0.01)

    def test_the_burr_and_walls_can_hide_an_open_column(self):
        axes = tuple(np.arange(-12, 13) * 0.25 + x for x in ct.TOP)
        grid = SimpleNamespace(
            axes=axes, h=0.25, solid=np.ones((25,) * 3, bool), wear=np.ones((25,) * 3)
        )
        cols = np.zeros((25, 25), bool)
        cols[11:14, 11:14] = True
        w = SimpleNamespace(
            grid=grid, columns=cols, drive=SimpleNamespace(tip=ct.TOP + [4, 0, 2])
        )
        sample = ct.catalog()["034-L4-L"].sample()
        view = ct.View(w, sample, np.array([0.0, 0.0, 20.0]))
        self.assertEqual(view.read("dura"), dry.Seen(9 * 0.25**2, "dura"))
        w.drive.tip = ct.TOP + [0, 0, 0]
        self.assertEqual(view.read("dura"), dry.Seen(0.0, None))
        self.assertGreater(view(tool=False), 0)
        w.drive.tip = ct.TOP + [4, 0, 2]
        grid.wear[:, :, 12:14] = 0
        self.assertEqual(view.read("dura"), dry.Seen(0.0, None))

        class Area(ct.View):
            def __call__(self, tool):
                return self.area

        a = object.__new__(Area)
        a.area = 0.2
        self.assertIsNone(a.read("dura").tissue)
        a.area = 0.2001
        self.assertEqual(a.read("dura").tissue, "dura")


def observation(t=0.0):
    return dry.Observation(
        t, tuple(dry.Dry.plan.start_mm), np.zeros((50, 9)), 0.0, dry.Seen(0.0, None)
    )


class Disclosure(unittest.TestCase):
    def test_first_packet_only_and_result_only_after_both_attempts(self):
        class Fake:
            done = False
            end = "report"

            def __init__(self, case, fast):
                self.case = case

            def choose_lens(self, lens):
                self.lens = lens

            def observe(self):
                return observation()

            def step(self, message):
                self.done = isinstance(message, dry.Report)
                return observation(0.1)

            def result(self):
                return dict(
                    lens=self.lens, actual=asdict(ct.Reading.exact(self.case.place))
                )

        cases = ct.draw(wire.patients(labels=["p01.4", "p02.4"]), "034-L4-L", None)
        report = dict(outcome="handoff", tissue="unknown")
        messages = [
            dict(id=0, lens="head", arm=dict(target_mm=[0, 0, 4], speed_mm_s=1, rpm=0)),
            dict(id=1, report=report),
            dict(id=2, report=report),
        ]
        out = io.BytesIO()
        r, w = os.pipe()
        try:
            for message in messages:
                os.write(w, json.dumps(message).encode() + b"\n")
            wire.session(cases, fd=r, output=out, make=Fake, lens="tail")
        finally:
            os.close(r)
            os.close(w)
        rows = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual(
            [r["type"] for r in rows],
            [
                "hello",
                "observe",
                "observe",
                "terminal",
                "observe",
                "terminal",
                "complete",
            ],
        )
        self.assertNotIn("034-L4-L", json.dumps(rows[:-1]))
        self.assertNotIn("actual", json.dumps(rows[:-1]))
        plan = rows[0]["plan"]
        self.assertNotIn("thickness_mm", plan)
        self.assertEqual(
            (plan["angle_error_deg"], plan["thickness_error_mm"]), (5, 0.5)
        )
        self.assertEqual(set(plan["lenses"]), set(sight.LENS))
        client = Wrist(rows[0], "head")
        self.assertEqual(client(rows[1]["obs"])["lens"], "head")
        self.assertEqual(client.plan["thickness_mm"], cases[0][1].reading.thickness_mm)
        self.assertNotIn("lens", client(rows[2]["obs"]))
        self.assertNotIn("thickness_mm", plan)
        for i, (name, s) in zip((1, 4), cases):
            obs = rows[i]["obs"]
            self.assertEqual(obs["ct"], asdict(s.reading))
            self.assertNotEqual(obs["ct"], asdict(ct.Reading.exact(s.place)))
            self.assertEqual(obs["lens"], "tail")
        for i in (2, 3, 5):
            self.assertEqual(set(rows[i]["obs"]), set(wire.signals(observation())))
        self.assertEqual(
            [r["lens"] for r in rows[-1]["practice_results"]], ["head", "tail"]
        )
        for first, where in ((False, "head"), (True, "elsewhere")):
            with self.assertRaises(ValueError):
                wire._answer(
                    json.dumps(dict(messages[0], lens=where)).encode(),
                    0,
                    first_lens=first,
                )

    def test_motion_only_knows_the_supplied_reading_and_visible_area(self):
        reading = ct.Reading(8.0, -3.0, 19.0)
        for name in dry_shapes.POLICIES:
            policy = dry_shapes.policy(name, reading)
            self.assertIsInstance(policy(observation()), four.Motion)
            if name == "follow":
                self.assertFalse(hasattr(policy, "floor"))
            else:
                self.assertEqual(policy.inner.thick, 8.0)
                self.assertIs(policy.inner.bone, policy.floor)
                self.assertIsNone(policy.floor.reach_mm())
                policy.floor.seen = dry.Seen(0.2, None)
                self.assertEqual(policy.floor.opened_mm2, 0)
                policy.floor.seen = dry.Seen(0.25, "dura")
                self.assertEqual(next(policy.inner.widen(0.6)).tissue, "dura")
        with self.assertRaises(ValueError):
            dry_shapes.policy("level", reading)


class Reproduction(unittest.TestCase):
    def test_original_two_layer_paths_under_the_same_moving_marker(self):
        for way in check.WAYS:
            row = next(
                r
                for r in check.reference()
                if (r["site"], r["way"], r["breath_mm"], r["at"])
                == ("034-L4-L", way, 1.1, 0.13)
            )
            with self.subTest(way=way):
                trial = check.compare(row)
                self.assertAlmostEqual(
                    trial["area_mm2"], row["first_mm2"], delta=0.0051
                )
                self.assertAlmostEqual(trial["depth_mm"], row["first_mm"], delta=0.002)

    def test_every_saved_depth_against_the_development_reference(self):
        saved = json.loads((ct.ROOT / "benchmarks/dry-lamina-check.json").read_text())

        def key(r):
            return (r["site"], r["way"], r["breath_mm"], r["at"])

        reference = check.reference()
        data = {key(r): r for r in saved["rows"]}
        self.assertEqual(
            (len(reference), len(data), len(saved["rows"])), (140, 140, 140)
        )
        self.assertEqual(saved["reference"], check.BASE.name)
        self.assertEqual(saved["tolerance_mm"], 0.002)
        self.assertEqual(saved["source"], ct.SOURCE)
        self.assertEqual(saved["license"], ct.LICENSE)
        for expected in reference:
            row = data[key(expected)]
            with self.subTest(case=key(row)):
                self.assertEqual(row["reference_mm"], expected["first_mm"])
                error = row["depth_mm"] - expected["first_mm"]
                self.assertEqual(row["difference_mm"], error)
                self.assertLessEqual(abs(error), 0.002)
                self.assertAlmostEqual(
                    row["area_mm2"], expected["first_mm2"], delta=0.0051
                )
