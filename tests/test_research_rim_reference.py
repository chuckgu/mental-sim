"""Analytic contacts with an unyielding lip and a ramped upward traction."""

from unittest import TestCase
import numpy as np


def simple():
    from scripts.research.indentation import Fixture, Elastic
    from scripts.research.static_traction import Solid

    mesh = Fixture(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]),
        np.array([[0, 1, 2, 3]]),
        np.array([True, True, True, False]),
    )
    mu, lam = Elastic().lame_pa
    return Solid(mesh, Elastic()), (lam + 2 * mu) * 1e-6 / 9


class Contact(TestCase):
    def test_positive_reaction_only_at_closed_gap(self):
        from scripts.research.rim_reference import Rim

        solid, k = simple()
        # Three coincident rim samples. The total reaction must be unique.
        rim = Rim(solid, np.full((3, 1), 3), np.ones((3, 1)))
        for force in (-0.05, 0.0, 0.05, 0.15, 0.25):
            load = np.zeros_like(solid.points)
            load[3, 2] = k * force
            x, marks = rim.solve(load, 0.1)
            self.assertAlmostEqual(x[3, 2], 3 + min(force, 0.1), places=10)
            self.assertAlmostEqual(
                marks["rim_mn"], max(force - 0.1, 0) * k * 1000, places=8
            )
            self.assertAlmostEqual(
                marks["support_mn"], -1000 * k * min(force, 0.1), places=8
            )
            self.assertLess(marks["residual_n"], 1e-9)
            self.assertLess(marks["complement_n_mm"], 1e-10)
            self.assertAlmostEqual(marks["gap_mm"], max(0.0, 0.1 - force), places=10)

    def test_frictionless_height_constraint_distributes_to_nodes(self):
        from scripts.research.rim_reference import projected_step

        # Diagonal stiffness 1,2,4 N/mm. Midpoint of first edge hits the lip.
        compliance = np.diag([1.0, 0.5, 0.25])
        weights = np.array([[0.5, 0.5, 0.0], [0.0, 0.1, 0.9]])
        u = np.array([0.9, 0.3, -0.2])
        reaction = projected_step(compliance, weights, u)
        delta = u - compliance @ weights.T @ reaction
        np.testing.assert_allclose(weights @ delta, [0.0, -0.19], atol=1e-12)
        np.testing.assert_allclose(reaction, [1.6, 0.0], atol=1e-12)
        # An inactive additional duplicate inequality cannot change the solution.
        both = np.vstack((weights, weights))
        self.assertTrue(
            np.allclose(
                both.T @ projected_step(compliance, both, u), weights.T @ reaction
            )
        )

    def test_nonphysical_or_constrained_loading_is_rejected(self):
        from scripts.research.rim_reference import Rim

        s, _ = simple()
        for index, w in (
            ([3], [0.9]),
            ([0], [1.0]),
            ([9], [1.0]),
            ([3, 3], [2.0, -1.0]),
        ):
            self.assertRaises(ValueError, Rim, s, np.array([index]), np.array([w]))
        rim = Rim(s, np.array([[3]]), np.ones((1, 1)))
        self.assertRaises(ValueError, rim.solve, np.zeros_like(s.points), -0.1)
        self.assertRaises(ValueError, rim.solve, np.ones_like(s.points), 0.1)

    def test_applied_pressure_sums_and_projection_use_the_same_sector_coverage(self):
        from drillbench.studio.aspiration import Chamber
        from scripts.research.rim_study import Footprint

        for name in ("nerve", "dura", "muscle", "ligament"):
            chamber = Chamber(name, initial_mm=0.10)
            a = Footprint(chamber)
            cal = chamber.spring.mode
            for x in (0.0, -0.03, -0.08):
                q = cal.points(x)
                s, u = chamber.lip.state(0.10, x)
                opened, weights = a.loading(q, 0.10)
                self.assertAlmostEqual(s, opened, places=11)
                self.assertAlmostEqual(weights.sum(), 1.0, places=11)
                self.assertAlmostEqual(-weights @ cal.phi[:, 2], u, places=11)
            opened, weights = a.loading(cal.points(0.0), 0.35)
            self.assertEqual(opened, 1.0)
            self.assertEqual(weights.sum(), 0.0)
            opened, weights = a.loading(cal.points(0.0), 0.5)
            self.assertEqual(opened, 1.0)
            self.assertAlmostEqual(weights.sum(), 0.0)

    def test_fixed_pull_reproduces_control_and_transmitted_reaction(self):
        from scripts.research.aspiration_study import Case
        from scripts.research.rim_study import compare

        quiet = compare(Case("nerve", 0.05, None))
        self.assertEqual(quiet["deformed"]["rim_mn"], 0.0)
        self.assertAlmostEqual(quiet["deformed"]["gap_mm"], 0.05)
        pulling = compare(Case("ligament", 0.15, -20.0))
        self.assertGreater(pulling["applied_mn"], 0.0)
        for new in ("deformed", "modal"):
            r = pulling[new]
            self.assertGreaterEqual(r["rim_mn"], 0.0)
            self.assertGreaterEqual(r["gap_mm"], 0.0)
            self.assertLess(abs(r["rim_mn"] * r["gap_mm"]), 1e-8)
            self.assertLess(r["residual_n"], 1e-9)
            self.assertLessEqual(r["opening"], 1.0)
        for new in ("fine_modal", "fine_deformed"):
            r = pulling[new]
            self.assertAlmostEqual(r["plane_mm"], pulling["deformed"]["plane_mm"])
        self.assertAlmostEqual(
            sum(v for _, v in pulling["nodal_mn"]), pulling["applied_mn"]
        )
        f = pulling["deformed"]
        self.assertAlmostEqual(
            f["rim_mn"] - f["support_mn"], pulling["applied_mn"], delta=1e-5
        )

    def test_closed_contact_converges_after_a_roundoff_scale_gap(self):
        from scripts.research.aspiration_study import Case
        from scripts.research.rim_study import compare

        r = compare(Case("ligament", 0.05, -20.0))
        for key in ("deformed", "fine_deformed"):
            x = r[key]
            self.assertLess(x["residual_n"], 1e-10)
            self.assertTrue(x["contact"])
            self.assertAlmostEqual(x["gap_mm"], 0.0, places=11)
            self.assertLess(x["complement_n_mm"], 1e-11)

    def test_archive_resolves_both_samplings_at_the_same_plane_and_traction(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "benchmarks"
        raw = json.loads((root / "aspiration.json").read_text())["cases"][::3]
        rows = json.loads((root / "rim.json").read_text())["cases"]
        self.assertEqual(len(rows), 96)
        for a, r in zip(raw, rows, strict=True):
            self.assertEqual(a["case"], r["case"])
            self.assertEqual(a["attached_before_close"], r["dynamic"]["contact"])
            self.assertAlmostEqual(
                a["hold_reaction_mn"], r["dynamic"]["rim_mn"], places=10
            )
            self.assertAlmostEqual(
                sum(f for _, f in r["nodal_mn"]), r["applied_mn"], places=11
            )
            for label in ("modal", "deformed", "fine_modal", "fine_deformed"):
                m = r[label]
                self.assertEqual(m["plane_mm"], r["modal"]["plane_mm"])
                self.assertLess(m["residual_n"], 1e-10)
                self.assertAlmostEqual(m["rim_mn"] * m["gap_mm"], 0.0, places=10)
                self.assertEqual(m["contact"], m["rim_mn"] > 1e-8)
                if "deformed" in label:
                    self.assertGreater(m["min_j"], 0.0)
                    self.assertLess(m["complement_n_mm"], 1e-11)
                    self.assertAlmostEqual(
                        m["rim_mn"] - m["support_mn"], r["applied_mn"], delta=1e-5
                    )
