from unittest import TestCase


class Design(TestCase):
    def test_each_tool_sees_both_an_isotropic_control_and_unilateral_fibres(self):
        from scripts.research.fiber_plan import design

        plan = list(design())
        self.assertEqual(len(plan), 24)
        self.assertEqual(len(set(plan)), len(plan))
        for tool in ("ball", "tube"):
            rows = [r for r in plan if r.tool == tool]
            dura = [r for r in rows if r.tissue == "dura"]
            self.assertEqual(
                [r.slack for r in dura if r.variant == "nominal"],
                [None, 0.0, 0.01, 0.03],
            )
            self.assertEqual(
                {r.kpa for r in rows if r.tissue == "ligament"},
                {7.0, 49.5, 82.7, 100.0, 218.5},
            )
            checks = [r for r in dura if r.variant != "nominal"]
            self.assertEqual(
                {r.variant for r in checks}, {"step", "pressure", "sampling"}
            )
            self.assertTrue(all(r.slack == 0.0 for r in checks))
            self.assertEqual(sorted(r.us for r in checks), [1000, 2000, 2000])
            self.assertEqual(sorted(r.penalty for r in checks), [4, 4, 8])
            self.assertEqual(sorted(r.n for r in checks), [8, 8, 16])
