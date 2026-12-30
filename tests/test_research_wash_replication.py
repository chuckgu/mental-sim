"""The grid experiment may compare only verified, version-matched clocks."""

from copy import deepcopy
from dataclasses import asdict
from unittest import TestCase

from scripts.research.wash_series import design
from scripts.research.wash_replication import cases, match, verify


def fixture():
    cells, repeats = [], []
    for case in cases():
        if case.phase:
            continue
        cell = asdict(case)
        del cell["phase"]
        rows = [
            dict(
                history=case.label + str(n),
                series_digest=str(n),
                prefix="pre",
                floor_mm3=n / 1000,
                wall_s=3.0,
                wall_per_sim_s=0.3,
            )
            for n in range(10)
        ]
        cells.append(
            dict(**cell, offset_us=list(range(0, 10000, 1000)), measurements=rows)
        )
        if case.choice == "inside":
            repeats.append(
                dict(
                    case=asdict(case),
                    history=rows[0]["history"],
                    checks=[{"device_digest": case.label} for _ in range(2)],
                )
            )
    controls = dict(
        group="controls",
        profile=dict(device="test", source="a"),
        cells=cells,
        independent_repeat=repeats,
    )
    sample = {}
    for c in cases():
        x = next(x for x in cells if (x["path"], x["choice"]) == (c.path, c.choice))
        m = dict(x["measurements"][c.phase], wall_s=1.0, wall_per_sim_s=0.1)
        if c.choice == "inside" and c.phase == 0:
            m["trace_digest"] = c.label
        sample[c] = m
    return controls, sample


class ReplicatedGrid(TestCase):
    def setUp(self):
        self.controls, self.fresh = fixture()
        self.version = dict(device="test", source="b")

    def test_same_clocks_compared_under_one_new_solver(self):
        self.assertEqual(len(cases()), 30)
        self.assertLessEqual(set(cases()), set(design("controls")))
        checked = match(self.controls, self.version, self.fresh)
        self.assertEqual(checked["group"], "matched")
        self.assertEqual(checked["profile"], self.version)
        self.assertEqual(checked["original_source"], "a")
        self.assertEqual(len(checked["cells"]), 10)
        self.assertEqual(
            [x["offset_us"] for x in checked["cells"]], [[0, 3000, 6000]] * 10
        )
        self.assertEqual(checked["cells"][0]["measurements"][0]["wall_s"], 1.0)
        verify(self.controls, checked, self.version)

    def test_host_timing_is_the_only_exemption(self):
        for key, value in (
            ("prefix", "bad"),
            ("series_digest", "bad"),
            ("history", "bad"),
            ("floor_mm3", -0.0),
        ):
            sample = deepcopy(self.fresh)
            sample[cases()[0]][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                match(self.controls, self.version, sample)
        with self.assertRaises(ValueError):
            match(self.controls, dict(self.version, device="other"), self.fresh)
        self.fresh.pop(cases()[1])
        with self.assertRaises(ValueError):
            match(self.controls, self.version, self.fresh)

    def test_device_checks_and_input_sources_are_not_optional(self):
        report = match(self.controls, self.version, self.fresh)
        with self.assertRaises(ValueError):
            verify(self.controls, report, dict(self.version, source="c"))
        report["cells"][0]["measurements"][1]["history"] = "bad"
        with self.assertRaises(ValueError):
            verify(self.controls, report, self.version)
        first = next(c for c in self.fresh if "trace_digest" in self.fresh[c])
        self.fresh[first]["trace_digest"] = "different"
        with self.assertRaises(ValueError):
            match(self.controls, self.version, self.fresh)
        del self.fresh[first]["trace_digest"]
        with self.assertRaises(ValueError):
            match(self.controls, self.version, self.fresh)
        self.fresh[first]["trace_digest"] = first.label
        self.controls["independent_repeat"][0]["checks"][1]["device_digest"] = "changed"
        with self.assertRaises(ValueError):
            match(self.controls, self.version, self.fresh)
