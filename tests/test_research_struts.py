"""Flutes that thin out toward the tip, and struts that are cut one by one."""

from dataclasses import replace
import base64
import math
import unittest

import numpy as np

from drillbench.studio.contact_law import ball_contact, reaction
from drillbench.studio.cut import Layer
from drillbench.studio.fluted import EDGES, FLUTED, RATIOS, SPACED, fitted, spaced
from drillbench.studio.lamina import (
    TOP,
    Experiment,
    Lamina,
    alarm_and_limit,
    entry_limit,
    normal_sweep,
    specimen,
)
from drillbench.studio.milling import Mill
from drillbench.studio.struts import mineral, piece, struts, swell_mm
from drillbench.studio.sweep import Sweep, simulate

NET = Lamina(net=3)
CASE = Experiment(lamina=NET, fluted_law=SPACED, width=0.0)


class Flutes(unittest.TestCase):
    def test_spacing_along_a_circle_is_that_of_the_equator(self):
        reach = np.array([1.0, 0.75, 0.5, 0.25, 0.1, 0.0])
        np.testing.assert_allclose(spaced(8, reach), [8, 6, 4, 2, 2, 2])
        np.testing.assert_array_equal(spaced(1, reach), 1.0)
        self.assertEqual(spaced(8, 1.02), 8)  # a cell just outside the ball
        old, new = (replace(Mill.for_stage("bulk"), law=k) for k in (FLUTED, SPACED))
        self.assertEqual(old.flutes(np.array([0.2, 1.0])), 8)
        np.testing.assert_allclose(new.flutes(np.array([0.825, 1.65])), [4, 8])

    def test_every_assumption_is_fitted_again_and_the_first_version_stays(self):
        for k in RATIOS:
            for z in EDGES:
                a, b = fitted(k, z), fitted(k, z, SPACED)
                self.assertNotEqual(a.u_ref, b.u_ref)
                self.assertEqual((b.normal_ratio, b.rub_mpa), (k, 0.0))
        with self.assertRaises(ValueError):
            fitted(1.0, 8, "fluted-area/1")
        self.assertEqual(Mill.for_stage("bulk").law, FLUTED)
        self.assertEqual(Experiment().mill().law, FLUTED)
        with self.assertRaises(ValueError):
            Experiment(burr="diamond", fluted_law=SPACED)

    def test_an_upright_burr_moving_sideways_takes_one_bite_everywhere(self):
        patch = ball_contact(
            1.65, 1.0, 3.0, 80000, 8, tilt_deg=90.0, order=64, passing=spaced
        )
        inner = patch.lever > 1.65 * 0.26
        across = np.hypot(*patch.outward[:, :2].T)
        turn = patch.outward[:, 1] / across
        bite = patch.bite_um[inner] / turn[inner]
        np.testing.assert_allclose(bite, 3.0 * 60000 / (80000 * 8), rtol=1e-9)

    def test_force_changes_less_with_the_drill_angle(self):
        def newton(law, tilt):
            tool = replace(Mill.for_stage("bulk"), law=law)
            return math.hypot(*normal_sweep(tool, 0.75, 2.0, tilt=tilt).force_n)

        first, second = (
            max(newton(k, a) for a in (20, 40, 60, 90)) / newton(k, 20)
            for k in (FLUTED, SPACED)
        )
        self.assertGreater(first, 1.35)
        self.assertLess(second, 1.2)

    def test_guards_follow_the_law(self):
        for a, b in zip(
            (*alarm_and_limit(0.75), *entry_limit()),
            (*alarm_and_limit(0.75, SPACED), *entry_limit(SPACED)),
            strict=True,
        ):
            self.assertLessEqual(b, a)
        world = Sweep(CASE)
        self.assertEqual(world.axial, entry_limit(SPACED))
        self.assertEqual(world.lateral, alarm_and_limit(0.75, SPACED))


class Net(unittest.TestCase):
    def test_a_block_holds_its_share_of_bone_on_both_grids(self):
        for lamina in (
            NET,
            Lamina(net=20, fraction=0.13),
            Lamina(net=31, fraction=0.35, thickness=5.0),
        ):
            for h in (1 / 3, 1 / 6):
                g = specimen(Experiment(lamina=lamina), h=h)
                z = g.axes[2] - TOP[2]
                depth = np.minimum(-z, lamina.thickness + z)
                edge = lamina.shell + lamina.transition
                deep = depth > edge + 0.5 * h
                share = g.mineral[:, :, deep][g.solid[:, :, deep]]
                self.assertAlmostEqual(share.mean(), lamina.fraction, delta=0.012)
                self.assertGreater(share.std(), 0.12)
                dense = (depth > 0) & (depth < lamina.shell - 0.5 * h)
                shell = g.mineral[:, :, dense][g.solid[:, :, dense]]
                np.testing.assert_allclose(shell, 0.95)
        self.assertIsNone(specimen(Experiment()).mineral)
        for wrong in (-1, 32, 1.0, True):
            with self.assertRaises(ValueError):
                Lamina(net=wrong)

    def test_more_bone_means_thicker_struts(self):
        grown = [swell_mm(replace(NET, fraction=f)) for f in (0.13, 0.24, 0.35)]
        self.assertTrue(np.all(np.diff(grown) > 0.02))
        self.assertLess(abs(grown[1]), 0.015)
        self.assertEqual(piece(Lamina()), ((0.0, 0.0, 0.0), 0.0))

    def test_what_the_endoscope_shows_is_what_the_burr_meets(self):
        rng = np.random.default_rng(4)
        h = 1 / 6
        cells = [np.arange(-12, 13) * h, np.arange(-12, 13) * h]
        depths = -(np.arange(12, 24) + 0.5) * h
        share = mineral(NET, (*cells, depths), 6.0, 0.95)
        at = np.stack([rng.integers(0, n, 3000) for n in share.shape], axis=1)
        axes = (*cells, depths)
        points = np.stack([a[k] for a, k in zip(axes, at.T, strict=True)], axis=1)
        place, swell = piece(NET)
        gap = struts(points + place) - swell  # as the picture asks for it
        found = share[tuple(at.T)]
        self.assertGreater(np.mean(gap[found > 0.9] < 0.0), 0.99)
        self.assertGreater(np.mean(gap[found < 0.05] > 0.0), 0.99)

    def test_browser_gets_the_struts_of_this_specimen(self):
        from drillbench.studio.facies import lattice

        low, high = tuple(TOP + [-4.7, -5.7, -6.5]), tuple(TOP + [4.7, 5.7, 0.8])
        net, plain = lattice(NET, low, high), lattice(Lamina(), low, high)
        self.assertEqual(net["shape"], plain["shape"])
        self.assertNotEqual(net["gaps"], plain["gaps"])
        nx, ny, nz = net["shape"]
        level = np.frombuffer(base64.b64decode(net["gaps"]), "u1").reshape(nz, ny, nx)
        a, b = net["range_mm"]
        k, j, i = nz // 2, ny // 3, nx // 4
        point = np.array(net["origin_mm"]) + np.array([i, j, k]) * net["step_mm"] - TOP
        place, swell = piece(NET)
        gap = float(struts((point + place)[None])[0]) - swell
        self.assertAlmostEqual(
            a + level[k, j, i] / 255 * (b - a), np.clip(gap, a, b), delta=0.003
        )


class Cut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = simulate(CASE, capture=False)
        cls.even = simulate(
            replace(CASE, lamina=replace(NET, net=None)), capture=False
        )

    def spongy(self, trial):
        """Load in the middle of the spongy layer, in means over 50 ms."""
        s = trial.samples
        z = s["tip_mm"][:, 2] - TOP[2] - 1.65
        load = s["load_n"][(z < -2.9) & (z > -4.0) & (s["removed_mm3"] > 0)]
        return np.convolve(load, np.ones(25) / 25, "valid")

    def test_volumes_and_work_close(self):
        for t in (self.net, self.even):
            self.assertTrue(t.summary["path_complete"])
            self.assertLess(t.summary["volume_error_mm3"], 1.0e-9)
            self.assertLess(t.summary["work_error_j"], 1.0e-9)
            self.assertLess(t.summary["wear_error_mm3"], 1.0e-9)
        self.assertEqual(self.net.summary["model"], SPACED)
        self.assertEqual(self.net.summary["task"], "l4-milling/2")
        self.assertEqual(self.even.summary["task"], "l4-milling/2")
        self.assertEqual(Experiment().version, 1)
        self.assertEqual(Experiment(burr="diamond").version, 1)
        self.assertEqual(self.net.summary["specimen"]["net"], 3)

    def test_the_cut_takes_the_mineral_that_was_there(self):
        g = self.net.world.grid
        held = float((g.wear * g.mineral).sum()) * g.h**3
        self.assertAlmostEqual(g.mineral_mm3, held, delta=1.0e-6 * held)

    def test_load_varies_with_the_struts_about_the_same_mean(self):
        net, even = self.spongy(self.net), self.spongy(self.even)
        self.assertAlmostEqual(net.mean() / even.mean(), 1.0, delta=0.25)
        self.assertGreater(net.std(), 1.5 * even.std())

    def test_bone_comes_off_struts_and_marrow_out_of_gaps(self):
        g = self.net.world.grid

        def share(rows):
            rows = rows[rows["layer"] == Layer.TRABECULAR]
            at = [
                np.rint((rows["position_mm"][:, k] - g.lo[k]) / g.h).astype(int)
                for k in range(3)
            ]
            return np.average(g.mineral[tuple(at)], weights=rows["volume_mm3"])

        self.assertGreater(share(self.net.parcels), 0.42)
        self.assertLess(share(self.net.marrow), 0.24)

    def test_finer_cells_give_the_same_load(self):
        fine = self.spongy(simulate(CASE, h=1 / 6, capture=False))
        self.assertAlmostEqual(self.spongy(self.net).mean() / fine.mean(), 1, delta=0.1)

    def test_a_still_burr_presses_the_net_without_cutting(self):
        world = Sweep(CASE, start=TOP + np.array([0.0, 0.0, 1.65]))
        g = world.grid
        # Open the outer shell, so that the ball stands on spongy bone.
        g.solid[:, :, g.axes[2] > TOP[2] - 1.7] = False
        world.drive.tip[2] -= 1.6
        world.drive.target[2] -= 1.6
        world.drive.robot = None
        world.drive.set_rpm = world.drive.rpm = 0.0
        for _ in range(150):
            world.drive.step(world.drive.target + [0.0, 0.0, -0.002], 0.002, rpm=0.0)
        self.assertEqual(g.total_mm3, 0.0)
        self.assertGreater(world.drive.compacted_mm3, 0.0)
        self.assertGreater(world.drive.last.force_n[2], 0.5)


class Reaction(unittest.TestCase):
    def test_voxels_and_the_smooth_ball_agree_for_the_second_version(self):
        case = Experiment(fluted_law=SPACED, lamina=Lamina(shell=1.8), increment=0.75)
        world = Sweep(case, h=1 / 6)
        trial = simulate(case, h=1 / 6, capture=False)
        s = trial.samples
        first = (s["pass_no"] == 1) & (s["phase"] == "sweep")
        middle = first & (abs(s["tip_mm"][:, 1] - TOP[1]) < 0.8)
        tool = world.grid.mill
        steady = math.hypot(*normal_sweep(tool, case.layer_mm, case.feed).force_n)
        self.assertAlmostEqual(s["load_n"][middle].mean() / steady, 1.0, delta=0.08)
        plunge = ball_contact(
            1.65, 1.65, 1.0, 80000, 8, plunge=True, order=96, passing=spaced
        )
        self.assertLess(
            math.hypot(*reaction(plunge, tool.coefficients).force_n),
            entry_limit(SPACED)[0],
        )


if __name__ == "__main__":
    unittest.main()
