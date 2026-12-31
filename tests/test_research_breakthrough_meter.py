"""The arm observes a noisy shaft estimate, and time alignment cannot see ahead."""

import unittest
import numpy as np


class Meter(unittest.TestCase):
    def test_independent_normal_power_reading_preserves_pose_and_noisy_wrist(self):
        from scripts.research.breakthrough_meter import measure, PRIMARY_SD

        raw = np.random.default_rng(87).normal(0.0, 0.6, (60000, 7))
        before = raw.copy()
        x = measure(raw, 952)
        self.assertEqual(PRIMARY_SD, 0.5)
        np.testing.assert_array_equal(raw, before)
        np.testing.assert_array_equal(x[:, :6], raw[:, :6])
        np.testing.assert_array_equal(measure(raw[:500], 952), x[:500])
        self.assertFalse(np.array_equal(x, measure(raw, 953)))
        e = x[:, 6] - raw[:, 6]
        self.assertLess(abs(e.mean()), 0.007)
        self.assertLess(abs(e.std() - 0.5), 0.004)
        self.assertLess(abs(np.corrcoef(e[:-1], e[1:])[0, 1]), 0.01)
        np.testing.assert_array_equal(measure(raw, 952, sd=0.0), raw)
        np.testing.assert_allclose(
            measure(raw, 952, sd=2)[:, 6] - raw[:, 6], 4 * e, atol=1e-12
        )

    def test_same_seed_per_scenario_is_disjoint_across_splits(self):
        from scripts.research.breakthrough_meter import seeds
        from scripts.research.breakthrough_trace import selected

        s = seeds()
        self.assertEqual(len(s), 300)
        self.assertEqual(len(set(s.values())), 300)
        self.assertEqual([s[j] for j in selected("develop")], list(range(900, 1050)))
        self.assertEqual([s[j] for j in selected("evaluate")], list(range(1050, 1200)))

    def test_late_power_alignment_holds_force_not_future_power(self):
        from scripts.research.breakthrough_meter import measure

        raw = np.arange(300 * 7).reshape(300, 7).astype(float)
        plain = measure(raw, 13)
        for align in (False, True):
            r = measure(raw, 13, delay_ms=30, align=align)
            np.testing.assert_array_equal(r[:, :3], raw[:, :3])
            np.testing.assert_array_equal(r[15:, 6], plain[:-15, 6])
            np.testing.assert_array_equal(
                r[15:, 3:6], raw[:-15, 3:6] if align else raw[15:, 3:6]
            )
            s = raw.copy()
            s[180:, 6] += 100
            np.testing.assert_array_equal(
                r[:195], measure(s, 13, delay_ms=30, align=align)[:195]
            )
        for delay in (3, -10):
            with self.assertRaises(ValueError):
                measure(raw, 13, delay_ms=delay)
        with self.assertRaises(ValueError):
            measure(raw, 13, sd=-1.0)

    def test_adjacent_equal_windows_are_averaged_on_both_signals(self):
        from scripts.research.breakthrough_signal import channels, WINDOWS_MS
        from scripts.research.breakthrough_fit import limits

        self.assertEqual(WINDOWS_MS, (4, 10, 20, 30))
        rng = np.random.default_rng(9)
        a = rng.normal(size=(400, 7))
        a[:, 0] = np.linspace(-1.5, 2.5, 400)
        s = channels(a, (1.0, 0.0))
        for ms in WINDOWS_MS:
            n = ms // 2
            before = a[-2 * n : -n].mean(axis=0)
            after = a[-n:].mean(axis=0)
            f = before[5] - after[5]
            p = after[6] - before[6]
            self.assertAlmostEqual(s[f"axial{ms}"][-1], f)
            self.assertAlmostEqual(s[f"output{ms}"][-1], p)
            self.assertAlmostEqual(s[f"pair{ms}"][-1], p + 10 * f)
            np.testing.assert_allclose(limits(f"axial{ms}") * 10, limits(f"pair{ms}"))

    def test_fast_power_spike_is_attenuated_by_the_window(self):
        from scripts.research.breakthrough_signal import channels

        a = np.zeros((500, 7))
        a[:, 0] = np.linspace(-1.5, 1.5, 500)
        a[-1, 6] = 15.0
        a[-5:, 5] = -0.1
        s = channels(a, (1.0, 0.0))
        self.assertAlmostEqual(s["output10"][-1], 3.0)
        self.assertAlmostEqual(s["output30"][-1], 1.0)
        self.assertAlmostEqual(s["pair10"][-1], 4.0)

    def test_fit_observes_the_same_half_watt_reading_as_the_robot(self):
        from unittest.mock import patch
        from scripts.research import breakthrough_fit as fit
        from scripts.research.breakthrough_meter import measure

        raw = np.zeros((100, 7))
        data = dict(arm=raw, marker_mm=np.zeros(7))
        with patch.object(fit, "channels", return_value={}) as consume:
            fit.accumulate({}, dict(), data, seed=936)
        np.testing.assert_array_equal(consume.call_args.args[0], measure(raw, 936))

    def test_online_branch_and_offline_repetition_use_identical_noise(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.research.breakthrough_response import Forks, verified
        from scripts.research.breakthrough_meter import measure
        from scripts.research.breakthrough_trace import selected
        from tests.test_research_breakthrough_response import options, readings

        arm, m = readings()
        record = dict(arm=arm, marker_mm=m)
        key = 1050
        a = Forks(options(), power_seed=key)
        run = SimpleNamespace(capture=lambda: record, blocks=arm.reshape(-1, 50, 7))
        with patch(
            "scripts.research.breakthrough_response.triggers", return_value={}
        ) as see:
            a.observe(run)
            a.check(record)
            verified(
                dict(branches={}, power_seed=key, rules_sha256="match"),
                record,
                options(),
                "match",
                job=selected("evaluate")[0],
            )
            self.assertEqual(see.call_count, 3)
            for call in see.call_args_list:
                np.testing.assert_array_equal(call.args[0], measure(arm, key))
        with self.assertRaises(ValueError):
            verified(
                dict(branches={}, power_seed=900, rules_sha256="match"),
                record,
                options(),
                "match",
                job=selected("evaluate")[0],
            )

    def test_noise_and_lag_controls_are_not_retuned_and_include_the_buffer_delay(self):
        from scripts.research.breakthrough_report import measured_alarms
        from tests.test_research_breakthrough_report import facts, packet, spec

        data = packet()
        data["arm"][:, 6] = 0.0
        data["arm"][478:, 6] = 25.0
        config = spec()
        config["procedures"][0]["settings"]["power"]["threshold"] = 15.0
        got = measured_alarms(config, facts(first_s=0.85), data, 6.0, 1050)
        for name in ("sd0", "sd1", "sd2", "arm.power"):
            self.assertEqual(got[name]["post"]["sample"], 478)
        for name in ("late", "aligned"):
            self.assertEqual(got[name]["post"]["sample"], 493)
        self.assertEqual(
            got["late"]["post"]["alarm_us"] - got["sd0"]["post"]["alarm_us"], 30000
        )
        self.assertEqual(
            got["late"]["post"]["action_us"], got["sd0"]["post"]["action_us"]
        )
        self.assertEqual(
            config["procedures"][0]["settings"]["power"]["threshold"], 15.0
        )
