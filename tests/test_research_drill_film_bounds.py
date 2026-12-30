"""A fixed-coefficient comparison must not change the data-driven envelope."""

from dataclasses import asdict
from unittest import TestCase
from math import nan
from tests.test_research_drill_series import toy_record
from scripts.research import drill_film_bounds as study


class Bounds(TestCase):
    def test_both_flows_both_tools_and_constant_reference(self):
        plan = study.design()
        self.assertEqual(len(plan), 28)
        for tool in ("fluted", "diamond"):
            for q in (0, 150):
                sub = [c for t, c in plan if t == tool and c.bath.flow_ml_min == q]
                self.assertEqual(len(sub), 7)
                expected = {(a, b) for a in (3000, 10000, 30000) for b in (1000, 4500)}
                self.assertEqual(
                    {(c.bath.surface_w_m2k, c.bath.after_w_m2k) for c in sub},
                    expected | {(1000, 1000)},
                )
                for c in sub:
                    self.assertEqual(
                        (c.bone, c.other_to_water, c.bath.volume_ml), (0.15, 1.0, 2.0)
                    )
                    self.assertEqual((c.initial_c, c.bath.inlet_c), (37.0, 25.0))

    def test_recheck_rejects_clock_temperature_and_partition_edits(self):
        tape = toy_record()
        tool, c = study.design()[0]
        packet = study.run(tape, tool, c)
        self.assertEqual(packet["config"], asdict(c))
        self.assertEqual(len(packet["branches"]), 3)
        for name in ("depth_mm", "at_s", "canal_c"):
            row = packet["branches"][0]
            saved = row[name]
            row[name] = nan
            with self.assertRaises(ValueError):
                study.check(packet, tape.stops, tool, c)
            row[name] = saved
        packet["config"]["bone"] = 0.30
        with self.assertRaises(ValueError):
            study.check(packet, tape.stops, tool, c)
