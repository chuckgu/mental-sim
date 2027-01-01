"""Exchange and section snapshots on the three thermal representations."""

import json
from pathlib import Path
from unittest import TestCase

import numpy as np

from drillbench.engine import wp
from drillbench.skin import Beam, Laser, Layer, Optical, Patch, Resolution, Vessel
from drillbench.skin.heat import INSULATED


LINE = ((-0.28, 0.0), (0.28, 0.0))
BEAM = Beam(0.5, 9.0)


def devices():
    yield "cpu"
    if wp.is_cuda_available():
        yield "cuda:0"


def preparation(
    resolution=Resolution(0.04, cooldown_s=0.008, vessel_hold_s=0.003),
    *,
    boiling_c=100.0,
    device="cpu",
):
    patch = Patch(
        (0.64, 0.4),
        layers=(Layer("epidermis", 0.04), Layer("dermis", 0.28), Layer("fat", 0.08)),
        vessels=(Vessel(((-0.24, 0, 0.15), (0.24, 0, 0.15)), 0.10),),
        pitch_mm=0.01,
        segment_mm=0.24,
    )
    return Laser(
        patch, device=device, rays=8192, resolution=resolution, boiling_c=boiling_c, air=INSULATED
    )


def check_summary(a, b):
    for field in (
        "volume_mm3",
        "temperature_c",
        "peak_c",
        "minimum_c",
        "max_omega",
        "fraction_over_one",
        "fraction_at_boiling",
        "vapor_mg",
        "cell_peak_sum_mg",
        "fraction_dried",
    ):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)


class Snapshot(TestCase):
    def test_observing_and_empty_exchange_do_not_change_subsequent_results(self):
        def run(device, observe):
            sim = preparation(device=device)
            one = sim.fire(BEAM, 1.5, section=LINE)
            for duration in (0, 0.004, 0.03):
                sim.wait(duration)
                if observe:
                    before = sim.balance()
                    dirty = sim._dirty
                    sim.refill([False, False])
                    frame = sim.cut(LINE)
                    np.testing.assert_array_equal(frame.xy_mm, one.section.xy_mm)
                    np.testing.assert_array_equal(frame.z_mm, one.section.z_mm)
                    self.assertEqual(frame.omega.shape, (len(frame.z_mm), len(frame.xy_mm)))
                    self.assertEqual(frame.temperature_c.shape, frame.omega.shape)
                    self.assertEqual(sim._dirty, dirty)
                    self.assertEqual(sim.balance(), before)
            two = sim.fire(Beam(0.35, 2.0), 0.5)
            sim.wait(0.11)
            self.assertTrue(one.section.complete)
            return (
                two.light.quanta.numpy(),
                two.light.resolved.numpy(),
                sim.heat.state(),
                sim.nest.fine.state(),
                sim.heat.temperatures(),
                sim.heat.wall.state.numpy(),
                one.section.omega,
                one.section.temperature_c,
                sim.balance(),
            )

        for device in devices():
            with self.subTest(device=device):
                for a, b in zip(run(device, False), run(device, True), strict=True):
                    np.testing.assert_equal(a, b)

    def test_cut_matches_pulse_start_on_parent_and_late_grid(self):
        sim = preparation()
        for gap in (0, 0.001, 0.005, 0.08):
            sim.wait(gap)
            frame = sim.cut(LINE)
            pulse = sim.fire(BEAM, 1.5, section=LINE)
            np.testing.assert_array_equal(frame.omega, pulse.section.omega[0])
            np.testing.assert_array_equal(frame.temperature_c, pulse.section.temperature_c[0])
        with self.assertRaises(ValueError):
            sim.cut(((0, 0), (0, 0)))


class Refill(TestCase):
    def test_replacing_the_only_variable_absorber_restores_the_entire_photo(self):
        # Freeze all non-blood optics. At equal photon seeds even the paths
        # that traversed the altered lumen must match the pre-shot photo.
        medium = Optical(2.0, 160.0, 0.79)
        p = Patch(
            (0.6, 0.4),
            pitch_mm=0.01,
            layers=(Layer("dermis", 0.4, medium),),
            wall=medium,
            vessels=(Vessel(((-0.2, 0, 0.15), (0.2, 0, 0.15)), 0.12),),
        )
        sim = Laser(p, device="cpu", rays=8192)

        def photo():
            return sim.picture((460, 550, 630), seed=103).diffuse

        initial = photo()
        sim.fire(BEAM, 1.5)
        self.assertGreater(sim.damage()["blood"].fraction_over_one[0], 0)
        self.assertFalse(np.array_equal(photo(), initial))
        sim.refill([True])
        np.testing.assert_array_equal(photo(), initial)

    def test_rejects_bad_requests_before_mutation(self):
        sim = preparation()
        sim.fire(BEAM, 1.5)
        sim.wait(0.03)
        before = sim.balance()
        for mask in ([1, 0], [True], [[False, True]], True, [True, False, True]):
            with self.assertRaises(ValueError):
                sim.refill(mask)
        for temp in (float("inf"), -274, float("nan"), 101):
            with self.assertRaises(ValueError):
                sim.refill([True, False], temp)
        self.assertEqual(sim.balance(), before)

    def test_only_selected_lumen_changes_in_all_three_stages(self):
        for device in devices():
            self.check_stages(device)

    def check_stages(self, device):
        for mode in (
            None,
            Resolution(0.04, vessel_hold_s=0.003, cooldown_s=0.008),
            Resolution(0.04, vessel_margin_mm=None, cooldown_s=0.008),
        ):
            for gap in (0, 0.005, 0.04):
                with self.subTest(device=device, mode=mode, gap=gap):
                    sim = preparation(mode, device=device)
                    sim.fire(BEAM, 1.5, section=LINE)
                    sim.wait(gap)
                    before = sim.damage()
                    original = sim.cut(LINE)
                    cost = sim.balance()
                    self.assertGreater(before["blood"].max_omega[0], 0)
                    self.assertGreater(before["blood"].fraction_at_boiling[0], 0)
                    old = sim._optics(595).labels.numpy().copy()
                    sim.refill([True, False], blood_c=32.0)
                    self.assertEqual(sim.shots, 1)
                    self.assertAlmostEqual(sim.time_s, gap + 0.0015)
                    q = sim.damage()
                    for kind in ("wall", "epidermis", "dermis", "fat"):
                        check_summary(before[kind], q[kind])
                    for name in ("by_direction", "temperature_c", "peak_c", "omega"):
                        np.testing.assert_array_equal(
                            getattr(before["wall"].samples, name), getattr(q["wall"].samples, name)
                        )
                    b = q["blood"]
                    for key in (
                        "temperature_c",
                        "peak_c",
                        "minimum_c",
                        "max_omega",
                        "mean_conversion",
                        "fraction_over_one",
                        "fraction_at_boiling",
                        "vapor_mg",
                        "cell_peak_sum_mg",
                        "fraction_dried",
                    ):
                        value = getattr(b, key)
                        self.assertEqual(value[0], 32.0 if key.endswith("_c") else 0.0, key)
                        self.assertEqual(value[1], getattr(before["blood"], key)[1], key)
                    selected = np.array(
                        [t.name == "blood" and t.region == 0 for t in sim.patch.tags]
                    )[sim.patch.labels.ravel()]
                    expected = old.ravel().copy()
                    expected[selected] = sim.patch.labels.ravel()[selected]
                    np.testing.assert_array_equal(sim._optics(595).labels.numpy().ravel(), expected)
                    frame = sim.cut(LINE)
                    p = sim.patch
                    ix = np.floor(frame.xy_mm[:, 0] / p.xy + len(p.x) / 2).astype(int)
                    inside = selected.reshape(p.labels.shape)[:, len(p.y) // 2, ix]
                    self.assertTrue(inside.any())
                    for name, value in (("temperature_c", 32), ("omega", 0)):
                        new = getattr(frame, name)
                        np.testing.assert_array_equal(new[inside], value)
                        np.testing.assert_array_equal(
                            new[~inside], getattr(original, name)[~inside]
                        )
                    after = sim.balance()
                    self.assertGreater(after["refill_j"], 0.0)
                    self.assertAlmostEqual(
                        after["refill_j"],
                        cost["rise_j"] + cost["latent_j"] - after["rise_j"] - after["latent_j"],
                        delta=2e-8,
                    )
                    self.assertLess(after["relative"], 1e-4)
                    # Exchanging the same liquid at the same instant moves no further heat.
                    sim.refill([True, False], 32)
                    self.assertEqual(sim.balance(), after)
                    sim.wait(0.002)
                    self.assertGreater(sim.damage()["blood"].temperature_c[0], 32)
                    self.assertGreaterEqual(
                        sim.damage()["wall"].max_omega[0], q["wall"].max_omega[0]
                    )
                    self.assertLess(sim.balance()["relative"], 1e-4)

    def test_no_latent_heat_control_and_warm_inflow(self):
        sim = preparation(boiling_c=None)
        sim.refill([False, True], 35)
        self.assertGreater(sim.damage()["blood"].temperature_c[1], 33)
        self.assertLess(sim.balance()["refill_j"], 0)
        self.assertLess(sim.balance()["relative"], 1e-5)
        sim.reset()
        self.assertEqual(sim.balance()["refill_j"], 0)
        np.testing.assert_array_equal(sim.damage()["blood"].temperature_c, 33)

    def test_mixed_histories_survive_more_than_one_exchange_and_cooling_interval(self):
        sim = preparation(Resolution(0.04, vessel_margin_mm=None, cooldown_s=0.008))
        sim.fire(BEAM, 1.5)
        for left, gap in ((True, 0.0003), (False, 0.020), (True, 0.002)):
            which = [left, not left]
            sim.wait(gap)
            original = sim.cut(LINE)
            old = sim.damage()
            sim.refill(which, 31)
            frame = sim.cut(LINE)
            samples = sim.damage()
            idx = np.argmin(abs(frame.z_mm - 0.15))
            x = frame.xy_mm[:, 0]
            selected = (abs(x) < 0.18) & (x < -0.03 if left else x > 0.03)
            unselected = (abs(x) < 0.18) & (x > 0.03 if left else x < -0.03)
            np.testing.assert_array_equal(frame.temperature_c[idx, selected], 31)
            np.testing.assert_array_equal(frame.omega[idx, selected], 0)
            for u, v in (
                (frame.temperature_c, original.temperature_c),
                (frame.omega, original.omega),
            ):
                np.testing.assert_array_equal(u[idx, unselected], v[idx, unselected])
            check_summary(samples["wall"], old["wall"])
            self.assertLess(sim.balance()["relative"], 1.0e-4)
        sim.reset()
        np.testing.assert_array_equal(sim.cut(LINE).temperature_c, 33)
        np.testing.assert_array_equal(sim.cut(LINE).omega, 0)

    def test_an_unrepresented_segment_is_a_no_op(self):
        p = Patch((0.32, 0.32), vessels=(Vessel(((1.0, 0, 0.24), (1.0, 0.1, 0.24)), 0.1),))
        sim = Laser(p, device="cpu", rays=2048)
        sim.fire(BEAM, 1.5)
        before = sim.balance()
        sim.refill([True], blood_c=21)
        self.assertEqual(before, sim.balance())
        self.assertTrue(np.isnan(sim.damage()["blood"].fraction_over_one[0]))

    def test_late_exchange_preserves_capacity_of_the_solid_in_each_mixed_control_volume(self):
        sim = preparation()
        sim.fire(BEAM, 1.5)
        sim.wait(0.06)
        self.assertTrue(sim._dirty)
        self.assertIsNotNone(sim.heat.surface_parent)
        t = sim.heat.temperatures()
        patch = sim.patch
        selected = np.array([q.name == "blood" and q.region == 0 for q in patch.tags])[patch.labels]
        k, j, i = np.nonzero(selected)
        z = np.repeat(np.arange(len(sim.counts)), sim.counts)[k]
        v = patch.xy**2 * patch.dz * 1e-9
        tag = next(q for q in patch.tags if q.name == "blood")
        removed = np.zeros_like(t)
        where = (z, j // sim.factor, i // sim.factor)
        np.add.at(removed, where, v * tag.thermal.capacity * (t[where] - 31))
        sim.refill([True, False], 31)
        np.testing.assert_allclose(
            sim.heat.temperatures(), t - removed / sim.heat.cap, atol=2.0e-5, rtol=0
        )
        self.assertAlmostEqual(sim.balance()["refill_j"], removed.sum(), delta=1e-9)


class PairedExposures(TestCase):
    @classmethod
    def setUpClass(cls):
        record = Path(__file__).resolve().parents[1] / "benchmarks/skin-refill.json"
        cls.data = json.loads(record.read_text())

    def test_redness_recovers_only_over_the_exchanged_lumen(self):
        from scripts.research.skin_spectrum import KNOTS, lab

        self.assertEqual(tuple(self.data["bands_nm"]), KNOTS)

        def red(name):
            values = []
            for roi in self.data["pictures"][name]:
                measured = lab(roi["diffuse"])
                np.testing.assert_allclose(measured, roi["lab"], rtol=1.0e-10)
                values.append(measured[1])
            return np.array(values)

        start, exposed, end = map(red, ("fresh", "exposed", "left_only"))
        # A nontrivial exposure and an unchanged right-side control.
        self.assertTrue(np.all(exposed < 0.9 * start))
        self.assertLess(abs(end[0] / start[0] - 1), 0.02)
        self.assertLess(abs(end[1] / exposed[1] - 1), 0.02)
        self.assertLess(end[1], 0.9 * start[1])

    def test_replaying_second_light_on_a_cold_patch_isolates_retained_heat(self):
        trials = self.data["wall_pulse_end"]
        self.assertEqual([r["gap_s"] for r in trials], [1, 10])
        self.assertGreater(trials[0]["residual_heat_c"], trials[1]["residual_heat_c"])
        for r in trials:
            self.assertGreater(max(r["lumen_before"]), 0)
            np.testing.assert_array_equal(r["lumen_after"], 0)
            np.testing.assert_array_equal(r["wall_after"], r["wall_before"])
            self.assertGreater(r["post_refill"]["refill_j"], 0)
            self.assertEqual(r["replay"]["refill_j"], 0)
            self.assertAlmostEqual(
                r["after_second"]["absorbed_j"] - r["post_refill"]["absorbed_j"],
                r["replay"]["absorbed_j"],
            )
            for key in ("post_refill", "after_second", "replay"):
                self.assertLess(r[key]["relative"], 1.0e-4)
            self.assertAlmostEqual(r["excess_c"], r["second_c"] - r["fresh_c"])
            self.assertAlmostEqual(r["residual_heat_c"], r["second_c"] - r["cold_replay_c"])
            self.assertAlmostEqual(r["optical_change_c"], r["cold_replay_c"] - r["fresh_c"])
            self.assertGreater(r["residual_heat_c"], abs(r["optical_change_c"]))
