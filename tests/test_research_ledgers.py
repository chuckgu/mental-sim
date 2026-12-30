"""Replay public decisions and conservation from retained synthetic clocks."""

from copy import deepcopy
from dataclasses import asdict
import json
from unittest import TestCase

from drillbench.studio.bleed import Observation, reference
from scripts.research.bleed_study import Case
from scripts.research.ledgers import verify_fluid
from scripts.research.unloading import replay


def sample(t):
    material = dict(
        released=1.0, suspended=0.4, deposited=0.3, aspirated=0.1, exited=0.2
    )
    return dict(
        time_s=t,
        mouth_mm=[t * 50, 0, 0],
        water_ml=[2.0, 1.5, 0.5],
        mineral_mm3=material.copy(),
        marrow_mm3=material.copy(),
        roof_mm3=0.2,
        roof_mineral_mm3=0.1,
        roof_marrow_mm3=0.1,
        transmission=0.4,
        transmission_q1=0.6,
        half_transmission=0.4,
        half_transmission_q1=0.5,
        floor_visible=None,
        floor_visible_q1=None,
        half_floor_visible=None,
        half_floor_visible_q1=None,
    )


class ObservedLedgers(TestCase):
    def test_middle_tick_cannot_be_repaired_by_the_last(self):
        trace = [sample(t) for t in (0, 0.1, 0.2)]
        self.assertAlmostEqual(verify_fluid(trace)["max_speed_mm_s"], 50.0)
        with self.assertRaises(ValueError):
            verify_fluid([])
        with self.assertRaises(ValueError):
            verify_fluid([*trace, {**sample(0.3), "mouth_mm": None}])
        edits = [
            ("water_ml", [2.0, 1.49, 0.5]),
            ("mineral_mm3", {**trace[1]["mineral_mm3"], "suspended": 0.3}),
            ("marrow_mm3", {**trace[1]["marrow_mm3"], "deposited": 0.32}),
            ("mouth_mm", [5.01, 0.0, 0.0]),
            ("transmission_q1", 0.3),
            ("half_floor_visible_q1", 0.5),
            ("roof_mm3", 0.21),
            ("roof_mineral_mm3", 0.45),
        ]
        for key, value in edits:
            changed = deepcopy(trace)
            changed[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_fluid(changed)

    def test_storage_can_supply_or_absorb_flow_and_blood_is_a_subset(self):
        trace = [sample(0), sample(0.1), sample(0.2)]
        for i, r in enumerate(trace):
            storage = [0.0, -0.02, 0.03][i]
            r.update(
                water_ml=[2.0, 1.5 + 0.1 - storage, 0.5, storage, 0.08, 0.02],
                pressure_mmhg=24.0 + storage / 0.1,
                height_cm=50.0 + i * 0.5,
                blood_ml=0.1,
                blood_liquid_ml=0.06,
                blood_storage_ml=0.01,
                blood_portal_ml=0.02,
                blood_suction_ml=0.01,
                blood_reverse_ml=0.0,
            )
        self.assertLess(verify_fluid(trace, 0.1)["max_water_relative"], 1e-12)
        for key in ("blood_ml", "blood_liquid_ml", "pressure_mmhg", "height_cm"):
            changed = deepcopy(trace)
            changed[1][key] += 0.1
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_fluid(changed, 0.1)


class CommandReplay(TestCase):
    def test_pressure_arm_and_last_handoff_are_replayed(self):
        c = Case(28.0, -40.0, sensor=True, respond=True)
        policy = reference(c.path, vacuum=c.vacuum, respond=True)
        trace = []
        action = None
        for tick in range(31):
            obs = Observation(
                tick * 0.1,
                (0.6, 0.4, 0.3),
                170.0,
                170.0,
                0.0,
                24.0,
                (3.0, 0.0, 0.8),
                50.0,
                tick > 0,
            )
            row = dict(
                observation=asdict(obs),
                time_s=obs.time_s,
                pressure_mmhg=24.0,
                inlet_ml_min=169.5,
                portal_ml_min=169.0,
                suction_ml_min=0.0,
                mouth_mm=obs.mouth_mm,
                height_cm=obs.height_cm,
                actual_rpm=0.0 if tick else 80000.0,
            )
            if tick:
                row["action"] = action
            trace.append(row)
            action = asdict(policy(obs))
        self.assertTrue(action["hemostasis"])
        trace[-1]["terminal_action"] = action
        trace = json.loads(json.dumps(trace))
        self.assertEqual(replay(c, trace), 31)
        for key, value in (
            ("terminal_action", {**action, "hemostasis": False}),
            ("pressure_mmhg", 23.0),
            ("inlet_ml_min", 175.0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(c, trace[:-1] + [{**trace[-1], key: value}])


class PressurePorts(TestCase):
    def test_recover_boundary_forces_at_partially_and_fully_covered_tube(self):
        from drillbench.studio.hydraulics import Circuit, Supply
        from scripts.research.ledgers import verify_ports

        c = Circuit()
        rows = []
        for vacuum, opening in ((None, 1.0), (0.0, 1.0), (-20.0, 0.5), (-80.0, 0.0)):
            r = c.step(24.0, 0.001, Supply(50.0, vacuum), open_fraction=opening)
            rows.append(
                dict(
                    action=dict(valve=vacuum is not None, vacuum_mmhg=vacuum or 0.0),
                    pressure_mmhg=r.pressure_mmhg,
                    height_cm=50.0,
                    open_fraction=opening,
                    inlet_ml_min=r.inlet,
                    portal_ml_min=r.outlet,
                    suction_ml_min=r.suction,
                    storage_ml_min=r.storage,
                    blood_ml_min=r.blood,
                    seal_mn=r.seal_mn,
                )
            )
        self.assertLess(max(verify_ports(rows, c).values()), 1e-7)
        for key in (
            "seal_mn",
            "height_cm",
            "pressure_mmhg",
            "storage_ml_min",
            "open_fraction",
        ):
            broken = deepcopy(rows)
            broken[2][key] += 0.05
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_ports(broken, c)
        # Equal errors in inflow and outflow preserve the volume balance.
        rows[0]["inlet_ml_min"] += 1
        rows[0]["portal_ml_min"] += 1
        with self.assertRaises(ValueError):
            verify_ports(rows, c)

    def test_shut_supply_requires_zero_inlet_even_with_signed_storage(self):
        from drillbench.studio.hydraulics import Circuit
        from scripts.research.ledgers import verify_ports

        c = Circuit(r_out=0.143)
        r = dict(
            action=dict(valve=False, vacuum_mmhg=0.0, irrigation=False),
            pressure_mmhg=1.43,
            height_cm=50.0,
            open_fraction=1.0,
            inlet_ml_min=0.0,
            portal_ml_min=10.0,
            suction_ml_min=0.0,
            storage_ml_min=-10.0,
            blood_ml_min=0.0,
            seal_mn=0.0,
        )
        self.assertLess(max(verify_ports([r], c).values()), 1e-7)
        r["action"]["irrigation"] = True
        with self.assertRaises(ValueError):
            verify_ports([r], c)
