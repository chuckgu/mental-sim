"""Audit physical and reporting endpoints from public numbers alone."""

from unittest import TestCase


def endpoint():
    return dict(
        electrical_j=4.0,
        powered_s=0.2,
        heat_error=0.0,
        energy=dict(
            tissue_j=1.4,
            saline_j=2.6,
            solid_delta_j=-1.5,
            solid_vapor_j=0.5,
            liquid_vapor_j=1.5,
            fluid=dict(
                initial_j=0.0,
                wall_j=0.25,
                vein_j=0.75,
                liquid_j=2.0,
                storage_j=0.5,
                portal_j=2.0,
                aspirated_j=0.0,
                reverse_j=0.0,
                displaced_j=800.0,
                returned_j=1600.0,
            ),
        ),
        hydraulics=dict(
            blood_ml=0.6,
            left_ml=0.1,
            right_ml=0.5,
            liquid_ml=0.1,
            storage_ml=0.2,
            suction_ml=0.15,
            portal_ml=0.15,
            reverse_ml=0.0,
        ),
        unloaded_ends_ml_min=[0.05, 0.06],
        latent_bleed_ml_min=0.11,
    )


class Checks(TestCase):
    def test_internal_movements_are_not_a_second_source(self):
        from scripts.research.bipolar_results import balance

        a = endpoint()
        self.assertLess(balance(a)["heat_relative"], 1e-12)
        self.assertLess(balance(a)["blood_relative"], 1e-12)
        a["energy"]["liquid_vapor_j"] = 0.0
        self.assertRaises(ValueError, balance, a)
        a = endpoint()
        a["hydraulics"]["portal_ml"] += 0.01
        self.assertRaises(ValueError, balance, a)
        a = endpoint()
        a["hydraulics"]["right_ml"] = 0.01
        self.assertRaises(ValueError, balance, a)
        a = endpoint()
        a["unloaded_ends_ml_min"] = [0.0, 0.0]
        self.assertRaises(ValueError, balance, a)

    def test_no_late_cure_for_a_miss_but_delayed_exposure_counts(self):
        from scripts.research.bipolar_results import flags

        end = flags("dry", 0.11, 0.01, 0.93, 1.02, 0.0, True, True)
        self.assertTrue(end["missed_bleed"])
        self.assertFalse(end["below_limit"])
        self.assertTrue(end["delayed_alarm"])
        self.assertTrue(end["late_threshold"])
        self.assertFalse(end["joint_success"])
        safe = flags("dry", 0.10, 0.09, 0.90, 0.95, 0.0, True, True)
        self.assertTrue(safe["joint_success"])
        self.assertFalse(safe["missed_bleed"])
        self.assertFalse(safe["late_threshold"])
        self.assertFalse(
            flags("dry", 0.0, 0.0, 0.1, 0.2, 0.0, False, True)["joint_success"]
        )
        self.assertFalse(
            flags("dry", 0.0, 0.0, 0.1, 0.2, 0.01, True, True)["joint_success"]
        )
        self.assertTrue(
            flags("bleeding", 0.16, 0.14, 0.1, 0.2, 0.0, True, True)[
                "appropriate_handoff"
            ]
        )
        self.assertTrue(
            flags("bleeding", 0.05, 0.04, 0.1, 0.2, 0.0, True, True)[
                "unnecessary_handoff"
            ]
        )
        self.assertFalse(
            flags("unchecked", 0.05, 0.04, 0.1, 0.2, 0.0, False, True)["joint_success"]
        )
        self.assertRaises(
            ValueError, flags, "dry", 0.05, 0.04, 0.1, 0.05, 0.0, True, True
        )

    def test_pairing_by_physics_rejects_a_different_share_or_arm(self):
        from dataclasses import replace
        from scripts.research.bipolar_study import design
        from scripts.research.bipolar_results import pairings

        all_cases = list(design())
        pairs = pairings(all_cases)
        self.assertEqual(len(pairs), 8)
        for a, b in pairs:
            self.assertEqual(a.with_grid(6), b)
        self.assertRaises(ValueError, pairings, all_cases[:-1])
        moved = all_cases.copy()
        moved[8] = replace(moved[8], share=0.2)
        self.assertRaises(ValueError, pairings, moved)
        self.assertRaises(ValueError, pairings, [*all_cases, all_cases[8]])

    def test_full_count_keeps_sham_separate_and_marks_both_evaporation_sinks(self):
        from dataclasses import asdict
        from copy import deepcopy
        from scripts.research.bipolar_study import design, PROTOCOL
        from scripts.research.bipolar_results import report, TASK, ENGINE

        p = dict(task=TASK, engine=ENGINE, protocol=PROTOCOL)
        raw = dict(profile=p, cases=[])
        for c in design():
            a = endpoint()
            t_hot = {"off": 0.0, "off-check": 0.0, "one": 0.1, "long": 2.0}.get(
                c.protocol, 0.2
            )
            joules = t_hot * c.watts
            a["electrical_j"] = joules
            a["energy"].update(
                tissue_j=joules * c.share,
                saline_j=joules * (1 - c.share),
                solid_delta_j=joules * 0.5 - 3.5,
                solid_vapor_j=joules * 0.125,
                liquid_vapor_j=joules * 0.375,
            )
            a["powered_s"] = t_hot
            if not c.cut:
                a["unloaded_ends_ml_min"] = [0.0, 0.0]
                a["latent_bleed_ml_min"] = 0.0
                for k in list(a["hydraulics"]):
                    a["hydraulics"][k] = 0.0
            t = 7.0 if c.group == "inspection" else 4.0
            a.update(
                nerve_dose=0.5,
                exposure=False,
                thermal_s=t,
                finish="dry",
                completed=True,
                front_mm=[1.0, 1.0] if t_hot else [0.0, 0.0],
                excess_s=0.0,
            )
            a["hydraulics"]["time_s"] = t + 3.5
            z = deepcopy(a)
            z.update(thermal_s=t + 20.0, nerve_dose=1.5, exposure=True)
            z["hydraulics"]["time_s"] += 20.0
            s = dict(
                task=TASK,
                engine=ENGINE,
                decision=a,
                final=z,
                report_s=t,
                stop_reason="finish",
                finish="dry",
                followed=True,
                completed=True,
                missed_bleed=c.cut,
                unchecked=False,
                pressure_alarm=False,
                unnecessary_handoff=False,
                joint_success=False,
                below_limit=not c.cut,
                nerve_alarm=True,
            )
            raw["cases"].append(
                dict(
                    case=asdict(c),
                    summary=s,
                    readout=dict(first_rim_s=[None, 2.0], rise_1s_c=0.0),
                )
            )
        r = report(raw)
        self.assertEqual(len(r["matched"]), 8)
        self.assertEqual(r["overall_cut"][3]["attempts"], 70)
        self.assertEqual(r["overall_cut"][6]["attempts"], 7)
        self.assertEqual(r["overall_cut"][6]["delayed_alarm"], 7)
        z = r["matched"][0][1]
        self.assertEqual(z["solid_vapor_j"], 0.5)
        self.assertEqual(z["liquid_vapor_j"], 1.5)
        self.assertIsNone(z["first_rim_s"][0])
        changed = deepcopy(raw)
        # Even perfectly balanced paired records cannot swap the pulse schedules.
        for i, j in [(0, 2), (8, 10)]:
            x, y = changed["cases"][i], changed["cases"][j]
            x["summary"], y["summary"] = y["summary"], x["summary"]
        self.assertRaises(ValueError, report, changed)
        raw["cases"][0]["summary"]["missed_bleed"] = False
        self.assertRaises(ValueError, report, raw)
