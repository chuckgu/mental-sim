"""A dry electrode must not keep delivering the commanded power at any load."""

from unittest import TestCase
import math


class LowVoltage(TestCase):
    def test_voltage_is_peak_and_power_is_time_average(self):
        from drillbench.studio.rf_exchange import delivered

        self.assertEqual(delivered(0, None), 0)
        self.assertEqual(delivered(40, 427.31), 40)
        self.assertEqual(delivered(20, 902.5), 20)
        self.assertEqual(delivered(40, 451.25), 40)
        for w, r in [(20, 16570), (40, 902.5), (20, 10246), (10, 2849)]:
            p = delivered(w, r)
            self.assertLess(p, w)
            self.assertAlmostEqual(math.sqrt(2 * p * r), 190.0)
        for r in (None, 0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                delivered(20, r)

    def test_high_load_intervals_and_pauses(self):
        from scripts.research.rf_study import power_record, Case

        c = Case("test", pattern="short", second=False)
        t = [
            (0.1, 0.1, 451.25, False),
            (0.12, 0.1, 1805.0, True),
            (0.14, 0.4, 1805.0, False),
            (0.16, 0.1, 1805.0, False),
            (0.18, 0.1, 1805.0, False),
        ]
        q = power_record(c, t, 0.16)
        self.assertAlmostEqual(q["commanded_j"], 1.2)
        self.assertAlmostEqual(q["delivered_j"], 0.8)
        self.assertAlmostEqual(q["limited_s"], 0.04)
        q = power_record(c, t, 11.0)
        self.assertAlmostEqual(q["commanded_j"], 2.0)
        self.assertAlmostEqual(q["delivered_j"], 1.2)
        self.assertAlmostEqual(q["limited_s"], 0.08)
        self.assertEqual(q["peak_v"], 190.0)
        self.assertEqual(q["max_ohm"], 1805.0)
        self.assertAlmostEqual(q["tissue_j"], 0.18)
        q = power_record(Case("test", watts=0), [], 11.0)
        self.assertEqual(q["delivered_j"], 0)
        self.assertIsNone(q["max_ohm"])

    def test_independent_voltage_integral(self):
        from scripts.research.rf_reconcile import integrate

        pulses = [(0.1, 0.14, 20)]
        history = [(0.10, 0.4, 1805.0, False), (0.12, 0.1, 200.0, True)]
        actual, heated, _ = integrate(pulses, history, peak_v=190)
        self.assertAlmostEqual(actual, 0.6)
        self.assertAlmostEqual(heated, 0.12)
        self.assertAlmostEqual(integrate(pulses, history)[0], 0.8)

    def test_voltage_ceiling_reaches_tissue_and_total_energy(self):
        from tests.test_research_rf_exchange import setup, advance
        from unittest.mock import patch
        from drillbench.studio.rf_exchange import Electrical

        original = Electrical._solve

        def high_load(obj):
            original(obj)
            obj.last_ohm = 1805.0

        with patch.object(Electrical, "_solve", high_load):
            t = setup(depth=0.88)
            advance(t, 20)
            energy = t.report()
            self.assertAlmostEqual(t.field.input_j, 0.01)
            self.assertAlmostEqual(energy.tissue_j, t.fraction * 0.01)
            self.assertAlmostEqual(t.by_material.sum(), 0.01)
            self.assertLess(energy.relative, 1e-6)
            self.assertAlmostEqual(t.audit()["last_ohm"], 1805.0)

    def test_both_history_identifiers_must_match(self):
        from scripts.research.rf_study import confirm

        a = dict(trace_digest="trace", updates_digest="electrical", supply={})
        self.assertEqual(
            confirm(a, a), dict(trace_digest="trace", updates_digest="electrical")
        )
        for k in a:
            with self.subTest(field=k), self.assertRaises(ValueError):
                confirm(a, dict(a, **{k: "changed"}))

    def test_reject_unsupported_clipping_and_unlogged_power(self):
        from scripts.research.rf_reconcile import supply_energy
        from scripts.research.rf_study import power_record, Case

        c = Case("test", pattern="short", second=False)
        history = [(0.1 + i / 50, 0.4, 1805 if i == 1 else 200, True) for i in range(5)]
        q = power_record(c, history, 11)
        pulses = [(0.1, 0.2, 20)]
        self.assertAlmostEqual(supply_energy(pulses, q), 1.8)
        self.assertAlmostEqual(supply_energy(pulses, q, at_s=0.13), 0.5)
        self.assertEqual(
            supply_energy([], power_record(Case("off", watts=0), [], 11)), 0
        )
        for change in [
            dict(delivered_j=2),
            dict(commanded_j=1.8),
            dict(limited_s=0),
            dict(peak_v=180),
            dict(max_ohm=1500),
            dict(limited=[]),
            dict(limited=[[0.09, 0.11, 1805]]),
            dict(limited=q["limited"] * 2),
            dict(limited=[[0.11, 0.13, 451.25]]),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                supply_energy(pulses, dict(q, **change))

    def test_change_is_limited_to_the_locked_records(self):
        from scripts.research.rf_reconcile import amendment
        from scripts.research.rf_study import design
        from unittest.mock import patch

        plan = list(design())
        key = dict(trace_digest="a", updates_digest="b")
        records = [dict(key, supply=dict(limited=[])) for _ in plan]
        import scripts.research.rf_reconcile as check

        for i, r in enumerate(records):
            r["source"] = check.SOURCE if i < 19 else check.AMENDED_SOURCE
        batch = dict(prior_count=19, rows=records, base_replay=key)
        with self.assertRaisesRegex(ValueError, "histories"):
            amendment(batch, plan)
        with patch.object(check, "digest", return_value=check.PRIOR_DIGEST):
            self.assertEqual(amendment(batch, plan), 19)
            for change in [dict(prior_count=18), dict(base_replay=None)]:
                with self.assertRaises(ValueError):
                    amendment(dict(batch, **change), plan)
            records[18]["supply"]["limited"] = [[0.1, 0.11, 5000]]
            with self.assertRaises(ValueError):
                amendment(batch, plan)

    def test_local_helper_files_are_not_part_of_the_official_run(self):
        from scripts.research.rf_reconcile import amendment
        from scripts.research.rf_study import design

        # The scheduling checkout had two old untracked display helpers.
        # Neither their union with the public files nor a blend is a trial source.
        checkout = "8055e2187f364add0c688977e5a16958c68c8e7d9370e7f2eaac50401c5be65b"
        plan = list(design())
        records = [dict(source=checkout) for _ in plan]
        with self.assertRaisesRegex(ValueError, "Mixed RF builds"):
            amendment(dict(prior_count=0, base_replay=None, rows=records), plan)

    def test_completed_trials_must_not_mix_limited_solver_versions(self):
        from scripts.research.rf_reconcile import (
            AMENDED_SOURCE,
            COMMAND_SOURCE,
            amendment,
        )
        from scripts.research.rf_study import design

        plan = list(design())
        rows = [dict(source=COMMAND_SOURCE) for c in plan]
        packet = dict(prior_count=0, rows=rows, base_replay=None)
        self.assertEqual(amendment(packet, plan, COMMAND_SOURCE), 0)
        rows[-1]["source"] = AMENDED_SOURCE
        for src in (AMENDED_SOURCE, COMMAND_SOURCE):
            with self.assertRaisesRegex(ValueError, "Mixed RF builds"):
                amendment(packet, plan, src)

    def test_lower_command_refreshes_the_current_reference_without_an_off_step(self):
        from tests.test_research_rf_exchange import setup, advance

        t = setup(depth=0.88)
        advance(t, 40)
        drive = t.drive.electrical
        self.assertAlmostEqual(drive.reference, 1 / (drive.h * 451.25))
        advance(t, 20)
        self.assertAlmostEqual(drive.reference, 1 / (drive.h * 902.5))
        self.assertEqual(t.evaluations, 2)
        self.assertEqual(t.pulses, 1)
