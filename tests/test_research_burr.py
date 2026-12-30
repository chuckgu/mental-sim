"""A tool selects exactly one measurement family. The policy sees its mount."""

from dataclasses import replace
import unittest


from drillbench.studio.contact_law import frozen
from drillbench.studio.fluted import FLUTED, AREA, fitted
from drillbench.studio.milling import Mill
from drillbench.studio.servo import Drive
from scripts.research.drive import coupon


class Mount(unittest.TestCase):
    def test_family_mismatch_rejected(self):
        for kw in [
            dict(law=FLUTED),
            dict(burr="fluted"),
            dict(burr="polish"),
            dict(normal_ratio=1.0),
        ]:
            with self.assertRaises(ValueError):
                Mill(**kw)
        tool = Mill.for_stage("bulk")
        for changes in (
            dict(law="size:bite"),
            dict(law="size-slip:speed"),
            dict(law=AREA),
            dict(edges=7),
            dict(normal_ratio=1.8),
            dict(burr="diamond"),
            dict(normal_ratio=None),
        ):
            with self.assertRaises(ValueError):
                replace(tool, **changes)
        with self.assertRaises(ValueError):
            Mill.for_stage("blind")

    def test_policy_knows_type_without_fit_or_assumptions(self):
        a = Mill.for_stage("bulk")
        b = Mill.for_stage("finish")
        self.assertEqual(a.burr, "fluted")
        self.assertEqual(a.law, FLUTED)
        self.assertEqual(b.burr, "diamond")
        self.assertNotEqual(a.tool_id, b.tool_id)
        self.assertEqual(a.observe(), replace(a, edges=4, normal_ratio=0.5).observe())
        self.assertEqual(b.observe(), replace(b, law="size-slip:speed").observe())
        self.assertEqual(set(a.observe()), {"tool_id", "burr", "diameter_mm", "aspect"})
        self.assertIs(a.coefficients, fitted(1.0, 8))
        self.assertIs(b.coefficients, frozen("size:bite"))

    def test_cost_changes_on_same_mechanical_trial(self):
        results = []
        for tool in (Mill.for_stage("bulk"), Mill.for_stage("finish")):
            tool = replace(tool, rpm=60000.0, plate=False)
            stock = coupon(1 / 3, tool)
            arm = Drive(stock, [0.0, 0.0, 1.65])
            for i in range(100):
                s = arm.step([0.0, 0.0, 1.65 - 0.003 * (i + 1)], 0.002)
                s.cut.validate()
            self.assertGreater(stock.total_mm3, 0)
            self.assertGreater(s.max_local_bite_um, 0.0)
            self.assertLess(abs(stock.residual_j), 1.0e-10)
            self.assertLess(s.overlap_mm, 0.1)
            results.append((stock.drive_j, stock.total_mm3, s.load_n))
        self.assertGreater(results[0][1], results[1][1])
        self.assertGreater(results[1][2], results[0][2])

    def test_extrapolations_reported(self):
        tool = Mill.for_stage("bulk")
        self.assertIn("diameter", tool.outside(80000.0, 2.0, 0.25))
        self.assertIn("local_bite", tool.outside(80000.0, 2.0, 0.501))
        self.assertIn("rpm", tool.outside(60000.0, 2.0, 0.49))
        self.assertIn("feed", tool.outside(80000.0, 0.5, 0.35))
        self.assertFalse(replace(tool, diameter=5.0).outside(80000.0, 2.0, 0.45))
        self.assertFalse(Mill(diameter=4.0).outside(40000.0, 0.75, 0.2))
