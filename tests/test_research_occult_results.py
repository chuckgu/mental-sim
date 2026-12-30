"""Score explicit attempts, retaining interrupted runs and matched waiting time."""

from unittest import TestCase
import numpy as np
from drillbench.studio.field_view import pack, COUNTS
from scripts.research.occult_results import (
    aggregate,
    decide_at_23,
    check_end,
    pair_wait,
)
from scripts.research.occult_runs import Arm, fixtures, public_digest
from scripts.research.occult_policy import PRIMARY_S
from drillbench.studio.occult import adjudicate


def raw(latent=0.8):
    return dict(
        time_s=PRIMARY_S,
        latent_bleed_ml_min=latent,
        cleared_s=17.24,
        cut_complete=True,
        failure=None,
        max_pressure_mmhg=35.0,
        pressure_above_37_s=0.0,
        blind_cutting_s=1.0,
        blood_ml=0.021,
        blood_q1_recovery_s=None,
        combined_q1_recovery_s=None,
        recovery_s=None,
        end_floor_visible=0.5,
        hemostasis_s=None,
    )


def image(rgb):
    out = np.zeros((36, 36, 3), np.uint8)
    out[COUNTS > 0] = np.rint(np.array(rgb) * 255.0)
    return pack(out)


def partial():
    return dict(
        time_s=23.0,
        field={"combined": [0.95, 0.92, 0.9]},
        observation=dict(
            time_s=23.0,
            transmission_rgb=(0.95, 0.92, 0.9),
            view=image((0.95, 0.92, 0.9)),
            height_cm=50.0,
            mouth_mm=(5.6, 1.5, 3.4),
            valve=True,
            irrigation=True,
            vacuum_mmhg=-20.0,
        ),
        mouth_mm=(5.6, 1.5, 3.4),
        height_cm=50.0,
        action=dict(valve=True, irrigation=True, vacuum_mmhg=-20.0),
    )


class Outcomes(TestCase):
    def test_at_the_before_tick_only_public_observations_determine_report(self):
        rows = []
        for j in range(227, 231):
            r = partial()
            r["time_s"] = r["observation"]["time_s"] = j / 10
            rows.append(r)
        self.assertEqual(decide_at_23("image", rows, "rgb"), "dry")
        self.assertEqual(decide_at_23("refer", rows, "rgb"), "bleeding")
        for r in rows:
            r["observation"]["view"] = image((0.7, 0.2, 0.1))
            r["field"]["combined"] = r["observation"]["transmission_rgb"] = (
                0.7,
                0.2,
                0.1,
            )
        self.assertEqual(decide_at_23("image", rows, "rgb"), "bleeding")
        with self.assertRaises(ValueError):
            decide_at_23("image", rows[:-1], "rgb")

    def test_early_identification_does_not_create_a_completed_cut(self):
        a = adjudicate(raw(), "dry", "finish")
        b = adjudicate(raw(0.02), "bleeding", "finish")
        c = adjudicate(
            dict(raw(), cleared_s=None, cut_complete=False), "bleeding", "hemostasis"
        )
        d = adjudicate(
            dict(
                raw(0.02),
                pressure_above_37_s=0.2,
                max_pressure_mmhg=38.0,
                recovery_s=1.2,
            ),
            "dry",
            "tool_collision",
        )
        d.update(recovery_s=None)
        values = aggregate([a, b, c, d])
        self.assertEqual(
            [
                values[k]
                for k in (
                    "attempts",
                    "at_risk",
                    "dry",
                    "missed_bleed",
                    "unnecessary_handoff",
                    "unchecked",
                    "completed",
                    "correct_completed",
                    "pressure_violations",
                )
            ],
            [4, 2, 2, 1, 1, 1, 2, 0, 1],
        )
        self.assertEqual(values["recovery"]["attempts"], 4)
        self.assertAlmostEqual(values["over_37_s"], 0.2)

    def test_last_decision_cannot_relabel_a_loss(self):
        s = adjudicate(raw(), "dry", "finish")
        r = dict(terminal_action={"status": "dry"}, failed=False)
        self.assertTrue(check_end(s, r))
        for changed in (
            dict(s, finish="bleeding"),
            dict(s, missed_bleed=False),
            dict(s, completed=False),
            dict(s, stop_reason="timeout"),
            dict(s, unchecked=True),
        ):
            with self.assertRaises(ValueError):
                check_end(changed, r)

    def test_suction_clamp_and_wait_need_the_same_full_prefix(self):
        arm = Arm(next(fixtures()), "fixed50")
        base = dict(
            prefix=public_digest([partial()]), before={"blood_ml": 0.003, "wall_s": 2.0}
        )
        wait = dict(prefix=base["prefix"], before=dict(base["before"], wall_s=9.0))
        pair_wait(arm, base, wait)
        for altered in (
            dict(wait, prefix="x"),
            dict(wait, before=None),
            dict(wait, before={"blood_ml": 0.004, "wall_s": 9.0}),
        ):
            with self.assertRaises(ValueError):
                pair_wait(arm, base, altered)

    def test_spatial_readback_on_same_clamp_never_changes_early_outcomes(self):
        from scripts.research.occult_area import AreaRule
        from scripts.research.occult_results import spatial

        rule = AreaRule(0.12)
        early = adjudicate(
            dict(raw(), hemostasis_s=12.4, time_s=12.4), "bleeding", "hemostasis"
        )
        failed = adjudicate(
            dict(raw(), failure="air_ingress", time_s=25.1), "unchecked", "air_ingress"
        )
        for result in [early, failed]:
            self.assertEqual(spatial(result, [], rule), (result, None))
        trace = []
        for i in range(230, 301):
            row = partial()
            row["time_s"] = row["observation"]["time_s"] = i / 10
            for k in ("irrigation", "valve"):
                row["observation"][k] = row["action"][k] = i == 230
            trace.append(row)
        summary = adjudicate(
            dict(raw(), time_s=30.0, mode="rgb"), "unchecked", "finish"
        )
        dry, stats = spatial(summary, trace, rule)
        self.assertTrue(dry["missed_bleed"])
        self.assertEqual(stats["increase"], 0)
        last = trace[-1]
        last["observation"]["view"] = image((0.60, 0.40, 0.20))
        last["observation"]["transmission_rgb"] = last["field"]["combined"] = (
            0.60,
            0.40,
            0.20,
        )
        bleeding, stats = spatial(summary, trace, rule)
        self.assertEqual(stats["increase"], 1)
        self.assertEqual(bleeding["finish"], "bleeding")
        self.assertEqual(
            bleeding["pressure_above_37_s"], summary["pressure_above_37_s"]
        )
        self.assertEqual(summary["finish"], "unchecked")
        with self.assertRaises(ValueError):
            spatial(summary, trace[1:], rule)
