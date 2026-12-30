"""Tentative pressure solves never mutate the cutting or contact model."""

import unittest
import numpy as np
from drillbench.studio.flexion import Body
from drillbench.studio.patch_pressure import Patch
from drillbench.studio.pressure_equilibrium import solve, Loaded
from scripts.research.pressure_patch_plan import design, STAGES


class Equilibrium(unittest.TestCase):
    def test_predeclared_two_positions_and_negative_pressures(self):
        rows = list(design())
        self.assertEqual(len(set(rows)), 14)
        self.assertEqual({q.centre for q in rows}, {(0.4, 0.5), (0.0, 0.0)})
        self.assertEqual(len(rows) * sum(map(len, STAGES)), 182)
        self.assertTrue(all(x > 0 for x in STAGES[0]))
        self.assertTrue(all(x < 0 for x in STAGES[1]))

    def test_unloaded_surface_has_no_offset_or_spurious_stress(self):
        b = Body("ligament", 7.6)
        patch = Patch(b.skin.faces)
        trial = solve(b, patch, 0.0)
        np.testing.assert_array_equal(trial.x, b.rest)
        self.assertEqual(trial.extra_mm3, 0.0)
        self.assertEqual(trial.energy_n_mm, 0.0)
        self.assertTrue(trial.positive)
        self.assertEqual(trial.iterations, 0)
        with self.assertRaises(ValueError):
            solve(b, patch, np.nan)

    def test_positive_pressure_increases_liquid_volume_and_balances_a_separate_nodal_solve(
        self,
    ):
        b = Body("dura", 6.6)
        patch = Patch(b.skin.faces, (0.4, 0.5))
        state = solve(b, patch, 0.25)
        self.assertGreater(state.extra_mm3, 0.0)
        self.assertGreater(state.energy_n_mm, 0.0)
        self.assertGreater(state.min_j, 0.0)
        self.assertTrue(state.positive)
        self.assertLess(state.residual_n, 1.0e-8)
        nodes = patch.integrate(state.x).load_n(0.25)
        self.assertLess(nodes[:, 0].sum(), 0.0)
        nodes[b.solid.fixed] = 0.0
        # The load is now prescribed. No pressure tangent or updated normal
        # is used in this independent solve from the undeformed state.
        other = b.solve((), applied_n=nodes)
        np.testing.assert_allclose(state.x, other.x, atol=1.0e-7, rtol=0.0)
        self.assertAlmostEqual(state.energy_n_mm, other.elastic_n_mm, places=9)
        np.testing.assert_array_equal(b.x, b.rest)
        self.assertNotIsInstance(b.solid, Loaded)

    def test_full_elastic_and_pressure_potential_and_tangent(self):
        b = Body("ligament", 7.6)
        patch = Patch(b.skin.faces, (0.4, 0.5))
        load = Loaded(b.solid, patch, -1.0)
        x = b.x.copy()
        x[~b.solid.fixed, 2] += 0.017
        u = np.random.default_rng(888).normal(size=x.shape)
        u[b.solid.fixed] = 0.0
        # Avoid coincident edges of the pitch grid during differencing.
        x += 0.002 * u
        _, g, _ = load.energy(x)
        dt = 1.0e-6
        e1, g1, _ = load.energy(x + dt * u)
        e0, g0, _ = load.energy(x - dt * u)
        self.assertAlmostEqual((e1 - e0) / (2 * dt), (g * u).sum(), places=8)
        np.testing.assert_allclose(
            (g1 - g0).ravel() / (2 * dt),
            load.tangent(x) @ u.ravel(),
            atol=1.0e-8,
            rtol=1.0e-6,
        )

    def test_discrete_surface_accounting_including_fractional_centres(self):
        from scripts.research.pressure_patch import sampler
        from drillbench.studio.flex_window import Window

        w = Window(6.0, "dura")
        patch = Patch(w.body.skin.faces, (0.4, 0.5))
        raster = sampler(w, patch)
        self.assertEqual(raster(w.body.rest), [0, 0])
        self.assertEqual(raster(w.body.rest - [0.0, 0.0, 1.0 / 3]), [81, 648])
        self.assertEqual(raster(w.body.rest + [0.0, 0.0, 1.0 / 3]), [-81, -648])

    def test_counter_excludes_ghost_layers_if_the_tissue_leaves_the_box(self):
        from scripts.research.pressure_patch import sampler
        from drillbench.studio.flex_window import Window, Deep

        w = Window(6.0, "ligament")
        patch = Patch(w.body.skin.faces)
        raw = w.body.rest
        raster = sampler(w, patch)
        expected = []
        # A complete translation beyond the end wall must not convert the
        # bottom ghost condition into an additional layer of liquid.
        for n in (3, 6):
            box = Deep(1.0 / n)
            x, y, z = box.xyz
            inner = (abs(x) < 1.5) & (abs(y) < 1.5) & (abs(z) < (-box.lower[2]))
            expected.append(int(np.count_nonzero(w.masks(box, raw)[0] & inner)))
        self.assertEqual(raster(raw - [0.0, 0.0, 5.0]), expected)
