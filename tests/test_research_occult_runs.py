"""A shared run is admissible only for exactly the same prescribed actions."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from drillbench.studio.occult import Control, Observation
from drillbench.studio.field_view import pack, COUNTS
from scripts.research.occult_policy import fixtures, Policy
from scripts.research.occult_runs import (
    Arm,
    design,
    matches,
    observe,
    public_digest,
    save,
    read,
)


def encoded(rgb):
    v = np.zeros((36, 36, 3), np.uint8)
    v[COUNTS > 0] = np.rint(np.array(rgb) * 255.0)
    return pack(v)


def records(strategy="fixed50", ending="release", signal=None):
    policy = Policy(strategy, ending)
    command = Control()
    trace = []
    for i in range(301):
        rgb = (0.7, 0.24, 0.12) if i == signal else (1.0, 1.0, 1.0)
        o = Observation(
            i / 10,
            rgb,
            command.mouth_mm,
            50.0,
            command.irrigation,
            command.valve,
            command.vacuum_mmhg,
        )
        row = dict(
            time_s=o.time_s,
            field=dict(combined=rgb),
            observation=dict(asdict(o), view=encoded(rgb)),
            mouth_mm=o.mouth_mm,
            height_cm=50.0,
            action=asdict(command),
            failed=False,
            pressure_mmhg=22.0,
        )
        trace.append(row)
        command = policy(o)
        if type(command) is not Control or command.hemostasis:
            row["terminal_action"] = asdict(command)
            break
    return trace


class CommonPath(TestCase):
    def test_cover_all_hidden_scenarios_even_when_commands_coincide(self):
        batch = list(design())
        self.assertEqual(len(batch), 108)
        self.assertEqual(len({a.label for a in batch}), 108)
        for case in fixtures():
            row = [a for a in batch if a.fixture == case]
            self.assertEqual(len(row), 6)
            self.assertEqual(len([a for a in row if a.wait]), 1)
            self.assertEqual([a.strategy for a in row if a.wait], ["fixed50"])

    def test_optics_at_the_last_control_clock_can_prevent_reuse(self):
        trace = records()
        self.assertTrue(matches(trace, Policy("colour50")))
        self.assertTrue(matches(trace, Policy("colour60")))
        self.assertFalse(matches(trace, Policy("fixed75")))
        self.assertFalse(matches(trace, Policy("fixed50", "wait")))
        self.assertFalse(matches(records(signal=229), Policy("colour60")))
        self.assertTrue(matches(records(signal=230), Policy("colour60")))
        # The field is still clear after the common action prefix. The
        # alternative report is evaluated before any valve is commanded.
        a = records(ending="image")
        self.assertTrue(matches(a, Policy("fixed50", "image")))
        self.assertFalse(matches(a, Policy("fixed50", "refer")))
        self.assertEqual(public_digest(trace[:231]), public_digest(a))

    def test_missing_or_wrong_final_report_rejected(self):
        a = records()
        a[-1]["terminal_action"]["status"] = "bleeding"
        self.assertFalse(matches(a, Policy("fixed50")))
        del a[-1]["terminal_action"]
        self.assertFalse(matches(a, Policy("fixed50")))
        a[-1]["failed"] = True
        self.assertTrue(matches(a, Policy("fixed50")))

    def test_sensor_and_hidden_field_are_never_substituted(self):
        r = records()[2]
        with self.assertRaises(ValueError):
            observe(r, "pressure")
        o = observe(r, "rgb")
        changed = deepcopy(r)
        changed["pressure_mmhg"] = 28.0
        self.assertEqual(observe(changed, "rgb"), o)
        for key, value in (
            ("height_cm", 51.0),
            ("transmission_rgb", (0.0, 0.2, 0.3)),
            ("irrigation", False),
            ("source", 49.1),
            ("pressure_mmhg", 22.0),
            ("view", encoded((1.0, 0.5, 0.3))),
            ("view", None),
        ):
            bad = deepcopy(r)
            bad["observation"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                observe(bad, "rgb")

    def test_shared_arm_requires_the_same_version_and_private_trajectory(self):
        a = next(design())
        b = Arm(a.fixture, "colour60")
        record = dict(trace=records())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = save(root, "v", a, a, record)
            self.assertEqual(
                saved["checksum"], save(root, "v", b, a, record)["checksum"]
            )
            with self.assertRaises(ValueError):
                read(root, b, "v2")
            # Same RGB commands are insufficient if the hidden original is different.
            record["trace"][7]["pressure_mmhg"] += 1.0
            with self.assertRaises(ValueError):
                save(root, "v", b, a, record)
