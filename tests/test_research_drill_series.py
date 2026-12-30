"""The primary comparisons and refinement rules are fixed before the study."""

from dataclasses import asdict, replace
from copy import deepcopy
from unittest import TestCase
import numpy as np

from drillbench.studio.drill_source import Passage
from scripts.research.drill_film import distribution
from scripts.research.drill_series import (
    base,
    primary,
    selection,
    refine,
    prescribe,
    verify,
    fingerprint,
    solve,
    TOOLS,
    MEDIA,
)


def film_data():
    obs = []
    groups = {}
    for i, phase in enumerate(("spin", "hold")):
        v = np.array([10.0, 100.0, 1000.0]) / (i + 1)
        sample = distribution([v])
        obs.append(
            dict(
                time_s=(i + 1) / 10,
                rotation_rpm=0.0 if i else 80000.0,
                phase=phase,
                count=len(v),
                **sample,
            )
        )
        groups[phase] = sample
    return dict(
        engine="atlas-l4-saline/6",
        task="l4-lavage/3",
        mechanics=1,
        length_mm=3.0,
        reach_mm=1.0,
        withdraw=False,
        suction_ml_min=0.0,
        peak_relative=1.0e-8,
        irrigation_ml_min=170.0,
        pitch_mm=1 / 3,
        pooled=groups,
        observations=obs,
        device="cpu",
    )


def toy_record():
    p = Passage((1, 1, 18), 1 / 3)
    for i in range(18):
        p.add(0.002, np.array([17 - i]), np.array([1.0]), np.array([0.005]))
    return p.finish(np.full(p.shape, 2), {})


class Study(TestCase):
    def test_reference_mechanical_record_and_film_have_distinct_versions(self):
        data = film_data()
        a = base("diamond", "flow")
        spec = prescribe(a, data)
        self.assertEqual(spec.bone, 0.15)
        self.assertEqual(spec.other_to_water, 1.0)
        self.assertEqual(spec.bath.flow_ml_min, 150.0)
        self.assertEqual(spec.bath.surface_w_m2k, data["pooled"]["spin"]["h50_w_m2k"])
        self.assertEqual(spec.bath.after_w_m2k, data["pooled"]["hold"]["h50_w_m2k"])
        self.assertEqual(prescribe(base("fluted", "still"), data).bath.flow_ml_min, 0.0)
        self.assertEqual(prescribe(base("fluted", "air"), data).bath.volume_ml, 0.0)
        for bad in (
            {"mechanics": 2},
            {"withdraw": True},
            {"peak_relative": 1.0e-3},
            {"task": "l4-lavage/2"},
            {"suction_ml_min": 120.0},
        ):
            with self.assertRaises(ValueError):
                fingerprint({**data, **bad})
        broken = deepcopy(data)
        broken["pooled"]["spin"]["h50_w_m2k"] *= 1.1
        with self.assertRaises(ValueError):
            fingerprint(broken)
        self.assertEqual(fingerprint(data), fingerprint(deepcopy(data)))

    def test_150_plus_six_controls(self):
        cases = primary()
        self.assertEqual(len(cases), 156)
        self.assertEqual(len(set(c.label for c in cases)), 156)
        self.assertEqual({(c.n, c.ms) for c in cases}, {(3, 2)})
        for t in TOOLS:
            for medium in MEDIA:
                subset = [c for c in cases if c.tool == t and c.medium == medium]
                self.assertEqual(
                    [c for c in subset if c.control],
                    [replace(base(t, medium), control=True)],
                )
                self.assertIn(base(t, medium), subset)
                self.assertEqual(len(subset), 4 if medium == "air" else 37)
        for bad in (
            dict(tool="other"),
            dict(ms=10),
            dict(n=2),
            dict(share=14),
            dict(after=5),
            dict(release=75),
        ):
            with self.assertRaises(ValueError):
                replace(base("fluted", "flow"), **bad)

    def test_selection_uses_peak_of_any_stop_but_never_a_control(self):
        rows = {}
        for c in primary():
            # Put the highest value at the 1 mm branch to detect
            # accidental selection by final surface temperature or dose.
            rows[c] = [
                dict(canal_c=40.0),
                dict(canal_c=999 if c.control else c.share),
                dict(canal_c=43.0 if c.share != 30 else 59.0),
            ]
        chosen = selection(rows)
        self.assertEqual(len(chosen), 12)
        self.assertTrue(all(not c.control for c in chosen))
        self.assertEqual(len(set(refine(chosen))), 36)
        for key in chosen:
            if key.share == 30 and key.medium != "air":
                self.assertEqual((key.spin, key.after, key.release), (5, 50, 100))
        rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):
            selection(rows)

    def test_ledger_and_branch_identity_are_checked_on_readback(self):
        tape = toy_record()
        c = base("fluted", "flow")
        cfg = prescribe(c, film_data())
        rows = solve(tape, c, cfg)
        verify(tape.stops, c, cfg, rows)
        for token, value in (("depth_mm", 0.123), ("at_s", 5.0), ("above_43_s", 100.0)):
            bad = deepcopy(rows)
            bad[0][token] = value
            with self.assertRaises(ValueError):
                verify(tape.stops, c, cfg, bad)
        for name in (
            "input_j",
            "tool_j",
            "chips_j",
            "vapor_j",
            "stored_j",
            "to_water_j",
            "effluent_j",
            "water_j",
            "to_burr_j",
            "wall_j",
        ):
            bad = deepcopy(rows)
            bad[2]["end"][name] += 0.001
            with self.assertRaises(ValueError):
                verify(tape.stops, c, cfg, bad)
        self.assertEqual(len(asdict(c)), 9)

    def test_readback_rejects_swapped_and_stale_cases(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts.research import drill_series as s
        import json
        from dataclasses import asdict

        with TemporaryDirectory() as td:
            folder = Path(td)
            t = toy_record()
            t.save(folder / "fluted-3-2.npz")
            cases = [base("fluted", "flow"), base("fluted", "air")]
            profile = dict(source="synthetic")
            info = {"stops": [asdict(a) for a in t.stops]}
            params = (
                folder,
                folder,
                profile,
                {cases[0].stream: info},
                film_data(),
                cases,
            )
            with self.assertRaises(FileNotFoundError):
                s.family(*params, check_only=True)
            with patch.object(s.work, "check", return_value=info):
                out = s.family(*params, 2, check_only=False)
            self.assertEqual(out, s.family(*params, check_only=True))
            self.assertEqual(
                out[cases[0]], s.solve(t, cases[0], prescribe(cases[0], film_data()))
            )
            p = folder / (cases[0].label + ".json")
            original = p.read_text()
            p.write_text((folder / (cases[1].label + ".json")).read_text())
            with self.assertRaises(ValueError):
                s.family(*params, check_only=True)
            corrupt = json.loads(original)
            corrupt["branches"][0]["end"]["tool_j"] += 0.001
            p.write_text(json.dumps(corrupt))
            with self.assertRaises(ValueError):
                s.family(*params, check_only=True)
            p.write_text(original)
            profile["source"] = "changed"
            with self.assertRaises(ValueError):
                s.family(*params, check_only=True)
