"""A second clock for field refresh, independent of the fluid rate."""

from unittest import TestCase
import numpy as np


class PoleGeometry(TestCase):
    @staticmethod
    def region():
        x = np.arange(-20, 21) / 10
        y = np.arange(-19, 20) / 10
        z = np.arange(-18, 32) / 10
        return x, y, z

    def test_submerged_end_and_insulating_band(self):
        from drillbench.studio.rf_domain import Tip, layout
        from drillbench.studio.rf_media import Tissue

        x, y, z = self.region()
        sheet = np.zeros((x.size, y.size, z.size), np.int32)
        sheet[:, :, :9] = Tissue.LIGAMENT
        for shape in ("coaxial", "split"):
            electrodes = layout(sheet, (x, y, z), Tip(shape, 0.0))
            self.assertFalse(electrodes.wrapped.any())
            np.testing.assert_array_equal(electrodes.labels, sheet)
            self.assertTrue(np.all(electrodes.metal[electrodes.wet] == 0))
            self.assertTrue(np.all(electrodes.metal[sheet > 0] == 0))
            self.assertTrue(electrodes.tool[20, 19, 18])
            self.assertTrue(electrodes.tool[20, 19, 41])
            self.assertTrue(electrodes.wet[28, 19, 32])
            if shape == "coaxial":
                v = electrodes.metal[20, 19]
                self.assertEqual(
                    (v[14], v[21], v[22], v[26], v[27], v[44], v[45]),
                    (1, 1, 0, 0, -1, -1, 0),
                )
            else:
                self.assertFalse(electrodes.metal[19:22].any())
                self.assertTrue(
                    (electrodes.metal[18:23, 19, 18] == [-1, 0, 0, 0, 1]).all()
                )

    def test_wrap_is_monotone_and_liquid_is_displaced_once(self):
        from drillbench.studio.rf_domain import Tip, layout

        x, y, z = self.region()
        labels = np.zeros((x.size, y.size, z.size), np.int32)
        labels[:, :, :11] = 3
        self.assertFalse(layout(labels, (x, y, z), Tip("split", 0.1)).wrapped.any())
        labels[:, :, 9:11] = 0
        previous = layout(labels, (x, y, z), Tip("split", 0))
        for d in (0.1, 0.5, 0.88):
            stage = layout(labels, (x, y, z), Tip("split", d))
            self.assertGreater(stage.wrapped.sum(), previous.wrapped.sum())
            self.assertFalse((previous.wrapped & ~stage.wrapped).any())
            self.assertTrue(np.all(stage.labels[:, :, :9] == 3))
            self.assertTrue(np.all(stage.labels[stage.wrapped] == 4))
            self.assertTrue(
                np.all(np.sum([stage.tool, stage.wet, stage.labels > 0], axis=0) == 1)
            )
            self.assertFalse(np.any(stage.wrapped[:, :, z > 0]))
            previous = stage
        for pair in (
            ("split", -0.1),
            ("coaxial", 0.89),
            ("mono", 0),
            ("split", float("nan")),
        ):
            with self.assertRaises(ValueError):
                Tip(*pair)

    def test_material_subdivision_preserves_centres_and_volume(self):
        from drillbench.studio.rf_domain import subgrid, coarsen

        labels = np.arange(60).reshape(3, 4, 5)
        axes = tuple(np.arange(n) / 3 - 1.4 for n in labels.shape)
        for factor in (1, 2, 4):
            child, xyz = subgrid(labels, axes, 1 / 3, factor)
            for a, b in zip(axes, xyz, strict=True):
                np.testing.assert_allclose(b.reshape(-1, factor).mean(axis=1), a)
            np.testing.assert_allclose(coarsen(child / factor**3, factor), labels)
        with self.assertRaises(ValueError):
            coarsen(labels, 2)


class Cooling(TestCase):
    def test_recompute_due_to_time_onset_and_dry_events(self):
        from drillbench.studio.rf_domain import Refresh

        s = Refresh()
        self.assertTrue(s.due(0, "first", False))
        s.record(0.0, "first")
        self.assertFalse(s.due(0.019, "first", False))
        self.assertTrue(s.due(0.02, "first", False))
        self.assertTrue(s.due(0.011, "second", False))
        self.assertTrue(s.due(0.011, "first", True))
        s.reset()
        self.assertTrue(s.due(0.019, "first", False))

    def test_after_dryout_energy_becomes_sensible(self):
        from drillbench.studio.rf_domain import flash

        hot = np.array([90, 110, 120, 135], float)
        cap = np.array([1, 1, 2, 2], float)
        limit = np.array([5, 100, 8, 10], float)
        used = np.array([0, 0, 5, 10], float)
        t, j = flash(hot, cap, limit, used)
        np.testing.assert_allclose(t, [90, 100, 118.5, 135])
        np.testing.assert_allclose(j, [0, 10, 3, 0])
        np.testing.assert_allclose(t * cap + j, hot * cap)
        self.assertTrue((j + used <= limit).all())
        for bad in (-cap, np.zeros(4)):
            with self.assertRaises(ValueError):
                flash(hot, bad, limit, used)
        with self.assertRaises(ValueError):
            flash(hot, cap, limit, used + 1)

    def test_warming_has_no_effect_on_the_frozen_saline_conductivity(self):
        from drillbench.studio.rf_domain import warmed

        labels = np.array([0, 1, 3, 4, 5, 7])
        sigma = np.ones(6)
        temp = np.array([42, 37, 25, 37, 100, 160])
        got = warmed(labels, sigma, temp, np.zeros(6, bool))
        np.testing.assert_allclose(got, [1, 1, 1 / 1.24, 1, 2.5 / 1.24, 2.5 / 1.24])
        np.testing.assert_allclose(warmed(labels, sigma, temp, np.ones(6, bool)), 1e-4)


class TimeStep(TestCase):
    def test_power_and_refresh_follow_hydration_and_contact(self):
        from drillbench.studio.rf_domain import Tip, layout
        from drillbench.studio.rf_drive import Drive

        x, y, z = PoleGeometry.region()
        x, y, z = x[::2], y[::2], z[::2]
        labels = np.zeros((len(x), len(y), len(z)), np.int32)
        labels[:, :, z <= -0.75] = 4
        r = layout(labels, (x, y, z), Tip("split", 0))
        source = Drive(r, 0.2)
        T = np.where(r.labels > 0, 37.0, 25.0)
        dry = np.zeros_like(labels, bool)
        blood = np.zeros_like(T)
        first = source.update(0.0, T, dry, blood)
        self.assertGreater(first.fractions[r.wet].sum(), 0)
        self.assertLess(first.fractions[r.wet].sum(), 1)
        self.assertIs(first, source.update(0.001, T, dry, blood))
        self.assertEqual(source.evaluations, 1)
        self.assertIsNot(first, source.update(0.020, T, dry, blood))
        self.assertEqual(source.evaluations, 2)
        hot = np.argmax(first.fractions * (labels > 0))
        dry.ravel()[hot] = True
        after = source.update(0.021, T, dry, blood)
        self.assertLess(after.fractions.ravel()[hot], first.fractions.ravel()[hot])
        self.assertEqual(source.evaluations, 3)
        self.assertIs(after, source.update(0.025, T, dry, blood))
        dry.ravel()[hot] = False
        source.update(0.026, T, dry, blood)
        self.assertEqual(source.evaluations, 4)
        source.reset()
        source.update(0.027, T, dry, blood)
        self.assertEqual(source.evaluations, 5)
        with self.assertRaises(ValueError):
            source.update(0.026, T, dry, blood)

    def test_blood_state_is_sampled_on_the_next_tick(self):
        from drillbench.studio.rf_domain import Tip, layout
        from drillbench.studio.rf_drive import Drive

        a = np.arange(-10, 11) * 0.25
        s = layout(np.zeros([len(a)] * 3, int), (a, a, a), Tip("coaxial", 0))
        rf = Drive(s, 0.25)
        dark = np.zeros(s.wet.shape, bool)
        t = np.full(s.wet.shape, 25.0)
        before = rf.update(0.0, t, dark, t * 0)
        self.assertIs(rf.update(0.019, t, dark, t / 25), before)
        after = rf.update(0.020, t, dark, t / 25)
        self.assertGreater(after.impedance_ohm, before.impedance_ohm)
        self.assertAlmostEqual(
            after.impedance_ohm / before.impedance_ohm, 1.45 / 0.7423306517, places=6
        )
        self.assertLess(after.error, 1e-7)
