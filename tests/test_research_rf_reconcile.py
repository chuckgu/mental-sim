"""An independent sum of RF source records and the resulting balances."""

from unittest import TestCase


class Inspect(TestCase):
    def test_every_pulse_must_begin_with_a_solve_and_end_within_20ms(self):
        from scripts.research.rf_reconcile import integrate

        pulses = [(0.1, 0.14, 20.0), (0.5, 0.52, 10.0)]
        history = [
            (0.1, 0.1, 100.0, False),
            (0.12, 0.3, 120.0, False),
            (0.121, 0.2, 150.0, True),
            (0.5, 0.9, 88.0, False),
        ]
        j, body, gap = integrate(pulses, history)
        self.assertAlmostEqual(j, 1.0)
        self.assertAlmostEqual(body, 0.04 + 0.006 + 0.076 + 0.18)
        self.assertAlmostEqual(gap, 0.02)
        for bad in (
            history[:-1],
            history[1:],
            history[:1] + history[2:],
            history + [(1.0, 0.3, 120.0, False)],
            history[:1] * 2 + history[1:],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                integrate(pulses, bad)
        self.assertEqual(integrate([], []), (0.0, 0.0, 0.0))

    def test_no_averaging_across_intervening_power_off(self):
        from scripts.research.rf_reconcile import schedule
        from scripts.research.rf_study import Case

        self.assertEqual(schedule(Case("off", watts=0), 11.0), [])
        self.assertEqual(schedule(Case("first", second=False), 11.0), [(0.1, 0.4, 20)])
        self.assertEqual(
            schedule(Case("three", pattern="three"), 0.55),
            [(0.1, 0.2, 20), (0.5, 0.55, 20)],
        )
        self.assertEqual(
            schedule(Case("long", pattern="long"), 11.0),
            [(0.1, 1.1, 20), (2.0, 3.0, 20)],
        )

    def test_gross_vapor_is_already_in_liquid_enthalpy(self):
        from scripts.research.rf_reconcile import balance

        fluid = dict(
            initial_j=0.0,
            wall_j=0.25,
            vein_j=0.5,
            liquid_j=2.0,
            storage_j=0.25,
            portal_j=2.0,
            aspirated_j=0.5,
            reverse_j=0.0,
            returned_j=0.3,
            displaced_j=0.8,
        )
        e = dict(
            fluid=fluid,
            tissue_j=2.0,
            saline_j=3.75,
            csf_j=0.25,
            solid_delta_j=1.5,
            solid_vapor_j=0.4,
            backing_vapor_j=0.1,
            liquid_vapor_j=1.2,
            liquid_condensed_j=0.7,
            liquid_latent_j=0.3,
        )
        # 6 + .75 enters. Solid+vapor accounts for 2, liquid and exports for 4.75.
        self.assertAlmostEqual(balance(e, 6.0), 0.0)
        for bad in (
            dict(e, liquid_condensed_j=1.21),
            dict(e, solid_vapor_j=1.0),
            dict(e, fluid=dict(fluid, portal_j=1.99)),
            dict(e, csf_j=0.0),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                balance(bad, 6.0)

    def test_hidden_flow_is_scored_at_decision_time_and_dose_after_cooling(self):
        from scripts.research.rf_reconcile import grade

        argument = ([64] * 4, 0.10001, 0.2, 0.0)
        self.assertTrue(grade(*argument)["missed_bleed"])
        self.assertFalse(grade(*argument)["joint_success"])
        self.assertTrue(grade([64] * 4, 0.1, 0.999, 0.0)["joint_success"])
        self.assertFalse(grade([64] * 4, 0.1, 1.0, 0.0)["joint_success"])
        self.assertFalse(grade([64] * 4, 0.1, 0.0, 1.0e-9)["joint_success"])
        self.assertTrue(grade([322] * 4, 0.1, 0.1, 0.0)["unnecessary_handoff"])
        self.assertTrue(grade([64, 65, 60, 0], 0.0, 0.0, 0.0)["unchecked"])
        self.assertTrue(grade(*argument, air=True)["unchecked"])
        with self.assertRaises(ValueError):
            grade([0, 0, 0], 0.1, 0.0, 0.0)

    def test_preparation_and_incisions_are_in_the_same_blood_ledger(self):
        from scripts.research.rf_reconcile import blood

        h = dict(
            blood_ml=0.3,
            left_ml=0.1,
            right_ml=0.2,
            liquid_ml=0.1,
            storage_ml=0.1,
            suction_ml=0.0,
            portal_ml=0.1,
            reverse_ml=0.0,
        )
        self.assertLess(blood(h), 1.0e-14)
        for bad in (
            dict(h, left_ml=0.2),
            dict(h, storage_ml=0.09),
            dict(h, liquid_ml=float("nan")),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                blood(bad)

    def test_empty_bundle_is_not_a_completed_study(self):
        from scripts.research.rf_reconcile import reconcile

        with self.assertRaises(ValueError):
            reconcile(dict(profile={}, rows=[]))
