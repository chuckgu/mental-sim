"""Scorer-only optical ablations must never reach the bleed controller."""

from dataclasses import asdict
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from drillbench.studio.blood_optics import beer
from drillbench.studio.field_view import combine, pack
from drillbench.studio.turbidity import ROI
from drillbench.studio.occult import Observation
from scripts.research.occult_area import Bounds
from scripts.research.occult_dust import capture, attribution, table


def movie(tau, length):
    d = np.zeros((*ROI.shape, 2), float)
    d[:, :, 0] = tau
    path = np.full(ROI.shape, length, float)
    rgb = beer(path[ROI])
    v = combine(d, path)
    attenuation = np.exp(-tau)
    field = dict(
        dust=[attenuation] * 3,
        blood=rgb.mean(axis=0).tolist(),
        combined=(rgb * attenuation).mean(axis=0).tolist(),
    )
    trace = []
    for t in (29.7, 29.8, 29.9, 30.0):
        o = Observation(
            t, tuple(field["combined"]), (3, 1, 1), 50.0, False, False, -20.0, view=v
        )
        trace.append(
            dict(time_s=t, field=field, observation=dict(asdict(o), view=pack(v)))
        )
        env = SimpleNamespace(trace=trace, tau=d, path=SimpleNamespace(mm=path))
        capture(env)
    return trace


class Attribution(TestCase):
    def test_no_part_of_evaluation_only_information_reaches_the_camera(self):
        rows = movie(1, 0)
        for r in rows:
            self.assertNotIn("components", r["observation"])
            self.assertEqual(r["components"]["dust_dark_bins"], 540)
        stats = attribution(rows, Bounds(10, 350), "bleeding")
        self.assertEqual(stats["end_dust_fraction"], 1.0)
        self.assertTrue(stats["dust_required"])
        self.assertTrue(stats["dust_sufficient"])
        self.assertEqual(stats["blood_only"], "dry")

    def test_combined_extinction_may_need_both_or_either_constituent(self):
        b = Bounds(10, 350)
        # Each alone transmits >0.5, together <0.5.
        joined = attribution(movie(0.41, 0.020), b, "bleeding")
        self.assertTrue(joined["dust_required"])
        self.assertFalse(joined["dust_sufficient"])
        both = attribution(movie(1, 0.10), b, "bleeding")
        self.assertFalse(both["dust_required"])
        self.assertTrue(both["dust_sufficient"])
        blood = attribution(movie(0, 0.10), b, "bleeding")
        self.assertFalse(blood["dust_sufficient"] or blood["dust_required"])
        dry = attribution(movie(0, 0), b, "dry")
        self.assertEqual(dry["end_dust_fraction"], 0.0)

    def test_mislabeled_or_missing_counterfactual_is_rejected(self):
        b = Bounds(10, 350)
        with self.assertRaises(ValueError):
            attribution(movie(1, 0), b, "dry")
        with self.assertRaises(ValueError):
            attribution(movie(1, 0)[:-1], b, "bleeding")
        for k, v in (
            ("dust_dark_bins", 2),
            ("blood", pack(combine(np.ones((*ROI.shape, 2)), np.zeros(ROI.shape)))),
        ):
            bad = movie(1, 0)
            bad[-1]["components"][k] = v
            with self.assertRaises(ValueError):
                attribution(bad, b, "bleeding")

    def test_dust_trigger_is_distinct_from_unnecessary_referral(self):
        joined = attribution(movie(0.41, 0.020), Bounds(10, 350), "bleeding")
        rows = [
            dict(components=c, results={"area": {"unnecessary_handoff": u}})
            for c, u in ((joined, True), (joined, False), (None, False))
        ]
        s = table(rows)
        self.assertEqual(s["observed"], 2)
        self.assertEqual(s["dust_required"], 2)
        self.assertEqual(s["dust_required_unnecessary"], 1)
        self.assertEqual(s["dust_sufficient"], 0)
