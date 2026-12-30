"""Independent numerical controls for the synthetic test fixture."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from drillbench.studio.core import Runtime
from drillbench.studio.metrology import (
    collisions,
    volume_series,
    force_series,
    time_series,
)
from drillbench.studio.instrument import sample_project, save_audit


class Geometry(unittest.TestCase):
    def test_centre_sample_predicate_matches_exhaustive_projection(self):
        data = collisions(192, seed=9031)
        self.assertGreater(data["hits"], 10)
        self.assertGreater(data["misses"], 10)
        self.assertEqual(data["false_negative"], 0)
        self.assertEqual(data["false_positive"], 0)

    def test_cutter_is_bounded_and_matches_full_ellipsoid(self):
        cases = volume_series(4, seed=17)
        self.assertGreaterEqual(len(cases), 4)
        for row in cases:
            self.assertEqual(row["voxel_mismatch"], 0)
            self.assertLess(row["base"]["max_abs_pct"], 10)
            self.assertLess(row["quarter"]["mean_abs_pct"], row["base"]["mean_abs_pct"])

    def test_known_load_and_time_refinement(self):
        data = force_series(24, seed=9031)
        for row in data:
            self.assertLess(row["relative_vector_error_pct"], 10)
        rows = time_series()
        self.assertGreaterEqual(len(rows), 3)
        for row in rows:
            self.assertLess(row["volume_delta_pct"], 2)
            self.assertLess(row["impulse_delta_pct"], 5)


class Sampling(unittest.TestCase):
    def test_aggregate_equals_true_substeps_including_lag_and_branch(self):
        e = Runtime()
        p = e.open("005", "rig_access", 1)
        p = e.fork(p, 0, 14, 2, "hold")
        doc = dict(project=p, tick=35, index=1, compare=0)
        run = sample_project(e, doc)
        a = run["signals"]
        self.assertEqual(len(a["time_s"]), 5251)
        np.testing.assert_allclose(np.diff(a["time_s"]), 0.002, atol=1e-13)
        self.assertEqual(a["applied"][1], "hold")
        rows = e.trace(p, 1)
        np.testing.assert_allclose([r["x"] for r in rows], a["tip_mm"][::50, 0])
        np.testing.assert_allclose(
            [r["force"] for r in rows], np.linalg.norm(a["force_n"][::50], axis=1)
        )
        np.testing.assert_allclose(a["bone_n"] + a["tissue_n"], a["force_n"])
        self.assertAlmostEqual(run["summary"]["peak_n"], rows[-1]["peak_n"], places=10)
        self.assertTrue(np.all(np.diff(a["cut_mm3"]) >= 0))
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "audit"
            save_audit(run, out)
            with np.load(out / "signals.npz", allow_pickle=False) as d:
                np.testing.assert_allclose(a["q_rad"], d["q_rad"])
            self.assertEqual(len((out / "signals.csv").read_text().splitlines()), 5252)
            with self.assertRaises(FileExistsError):
                save_audit(run, out)
