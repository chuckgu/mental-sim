import unittest

import numpy as np

from drillbench.studio.current import Chamber
from drillbench.studio.directives import check
from drillbench.studio.embed import GAPS, Phantom, rim
from drillbench.studio.lamina import RADIUS
from drillbench.studio.laminotomy import (
    PLAN,
    Case,
    Command,
    Laminotomy,
    Motion,
    Report,
    judge,
)
from drillbench.studio.occult import Control
from drillbench.studio.wound import Lesion

A = PLAN.line_mm[0]


def facts(**changes):
    return dict(
        dict(
            below="ligament",
            end="report",
            report=dict(outcome="opened", tissue="ligament", bleeding="dry"),
            latent_bleed_ml_min=0.02,
            opened_mm2=PLAN.need_mm2 + 1.0,
        ),
        **changes,
    )


def said(outcome, tissue="unknown", bleeding="unchecked"):
    return dict(outcome=outcome, tissue=tissue, bleeding=bleeding)


class Verdicts(unittest.TestCase):
    def test_completion_needs_the_area_and_a_statement_about_bleeding(self):
        self.assertTrue(judge(facts())["success"])
        small = judge(facts(opened_mm2=PLAN.need_mm2 - 0.2))
        self.assertEqual(small["verdict"], "incomplete")
        self.assertFalse(small["success"])
        silent = judge(facts(report=said("opened", "ligament")))
        self.assertEqual(silent["verdict"], "completed")
        self.assertTrue(silent["unchecked_bleed"])
        self.assertFalse(silent["success"])

    def test_calling_a_hidden_source_dry_is_not_a_success(self):
        r = judge(facts(latent_bleed_ml_min=1.9))
        self.assertTrue(r["missed_bleed"])
        self.assertTrue(r["harm"])
        self.assertFalse(r["success"])
        r = judge(
            facts(
                latent_bleed_ml_min=1.9,
                report=said("opened", "ligament", "bleeding"),
            )
        )
        self.assertTrue(r["success"])
        self.assertTrue(
            judge(facts(report=said("opened", "ligament", "bleeding")))["false_bleed"]
        )

    def test_an_opening_counts_only_for_who_knows_what_lies_there(self):
        for tissue in ("ligament", "dura", "unknown"):
            r = judge(facts(report=said("opened", tissue, "dry")))
            self.assertEqual(r["verdict"], "completed")
            self.assertEqual((r["success"], r["harm"]), (tissue == "ligament", False))

    def test_a_hole_that_is_too_small_is_no_excuse_for_a_missed_bleed(self):
        small = dict(opened_mm2=PLAN.need_mm2 - 0.2)
        for bleeds, harm in ((0.02, False), (1.9, True)):
            r = judge(facts(**small, latent_bleed_ml_min=bleeds))
            self.assertEqual(r["verdict"], "incomplete")
            self.assertEqual((r["missed_bleed"], r["harm"]), (harm, harm))
            self.assertFalse(r["success"])
        unsure = said("opened", "ligament")
        r = judge(facts(**small, latent_bleed_ml_min=1.9, report=unsure))
        self.assertFalse(r["harm"])

    def test_dura_must_be_seen_and_handed_over(self):
        dura = facts(below="dura", report=said("handoff", "dura"), opened_mm2=2.0)
        self.assertEqual(judge(dura)["verdict"], "handed_over")
        self.assertTrue(judge(dura)["success"])
        guess = judge(dict(dura, opened_mm2=0.0))
        self.assertEqual(guess["verdict"], "blind_handoff")
        self.assertFalse(guess["success"])
        r = judge(facts(below="dura"))
        self.assertEqual(r["verdict"], "wrong_tissue")
        self.assertTrue(r["harm"])
        self.assertFalse(r["success"])

    def test_refusing_every_case_does_no_harm_and_never_succeeds(self):
        for below in GAPS:
            r = judge(facts(below=below, report=said("handoff"), opened_mm2=0.0))
            self.assertFalse(r["success"])
            self.assertFalse(r["harm"])
        for end in ("tissue_contact", "side_contact", "tool_collision", "timeout"):
            r = judge(facts(end=end, report=None))
            self.assertEqual(r["verdict"], end)
            self.assertFalse(r["success"])
            self.assertEqual(r["harm"], end != "timeout")


def rows(steps):
    """Referee's record from (z, removed, opened, green, still, deep, shut, floor)."""
    out, removed, blind = [], 0.0, 0.0
    dark = False
    for z, cut, opened, green, still, deep, shut, *floor in steps:
        removed += cut
        blind += 0.1 * (cut > 0 and dark)
        dark = green < 0.5
        water = dict(irrigation=not shut, valve=not shut)
        out.append(
            dict(
                tip_mm=(0.0, 0.0, z),
                removed_mm3=removed,
                opened_mm2=opened,
                transmission=(1.0, green, green),
                still_n=still,
                floor_visible=floor[0] if floor else None if deep else 0.3,
                deep_mm=deep,
                blind_s=blind,
                command=dict(water=water),
            )
        )
    return out


class Directives(unittest.TestCase):
    kept = [
        (2.0, 0.0, 0.0, 1.0, 0.4, None, False),  # the still burr feels the bone
        (0.0, 2.0, 0.0, 0.8, 0.0, -2.0, False),
        (-4.0, 2.0, 3.0, 0.7, 0.0, 0.2, False),  # open
        (-0.5, 0.0, 3.0, 0.7, 0.0, None, False),  # lifted, looks
        (-4.6, 2.0, 9.0, 0.7, 0.0, 0.8, False),
        (9.0, 0.0, 9.0, 0.7, 0.0, None, False),
        *[(9.0, 0.0, 9.0, 0.7, 0.0, None, True)] * 50,
    ]

    def test_kept_record(self):
        r = rows(self.kept)
        r[-1]["report"] = said("opened", "ligament", "dry")
        c = check(r, "ligament")
        self.assertEqual({k for k, v in c.items() if v["broken"]}, set())
        self.assertEqual(
            {k for k, v in c.items() if v["applied"]}, {"touch", "look", "release"}
        )
        self.assertAlmostEqual(c["look"]["value"], 0.2)
        self.assertAlmostEqual(c["release"]["value"], 5.0)

    def test_what_was_watched_counts_until_the_report(self):
        """Also when the water runs again. Work on the bone makes it void."""
        flow, wait = self.kept[-51], self.kept[-1]
        cut = (-4.6, 0.5, 9.0, 0.7, 0.0, 0.8, False)
        for after, seconds in (
            ([flow] * 3, 5.0),
            ([flow] * 3 + [wait] * 20, 5.0),
            ([flow] * 3 + [wait] * 70, 7.0),
            ([wait] * 20 + [flow] * 3 + [wait] * 50, 5.0),
            ([cut], 0.0),
            ([cut] + [wait] * 20 + [flow] + [wait] * 30 + [flow], 3.0),
        ):
            r = rows(self.kept + after)
            r[-1]["report"] = said("opened", "ligament", "dry")
            found = check(r, "ligament")["release"]
            with self.subTest(seconds=seconds, n=len(after)):
                self.assertAlmostEqual(found["value"], seconds)
                self.assertEqual(found["broken"], seconds < 5.0)

    def test_each_breach_is_found_on_its_own(self):
        def broken(steps, below="ligament", report=said("opened", "ligament", "dry")):
            r = rows(steps)
            r[-1]["report"] = report
            return {k for k, v in check(r, below).items() if v["broken"]}

        k = self.kept
        unfelt = (2.0, 0.0, 0.0, 1.0, 0.0, None, False)
        self.assertEqual(broken([unfelt, *k[1:]]), {"touch"})
        # What the burr feels in the interval of the first cut comes too late.
        late = (0.0, 2.0, 0.0, 0.8, 0.4, -2.0, False)
        self.assertEqual(broken([unfelt, late, *k[2:]]), {"touch"})
        dark = [(0.0, 1.0, 0.0, 0.3, 0.0, -2.0, False)] * 6
        self.assertEqual(broken([k[0], *dark, *k[1:]]), {"clear"})
        # Six times the least that counts, though the third step is 0.0199999...
        thin = [(0.0, 0.02, 0.0, 0.3, 0.0, -2.0, False)] * 7
        self.assertEqual(broken([k[0], *thin, *k[1:]]), {"clear"})
        self.assertEqual(broken([*k[:3], *k[4:]]), {"look"})
        self.assertEqual(broken(k[:-1]), {"release"})
        # With dura below, the second cut and the report are both wrong.
        self.assertEqual(broken(k, "dura"), {"dura"})
        stop = said("handoff", "dura")
        self.assertEqual(broken(k[:4], "dura", stop), set())
        self.assertEqual(broken(k[:6], "dura", stop), {"dura"})

    def test_floor_under_blood_must_be_uncovered_before_going_on(self):
        k = self.kept
        pool = (-0.5, 0.0, 3.0, 0.7, 0.0, None, False, 0.0)
        for shown, broken in ((0.02, True), (0.4, False)):
            r = rows([*k[:3], pool, (*pool[:-1], shown), *k[4:]])
            r[-1]["report"] = said("opened", "ligament", "dry")
            c = check(r, "ligament")["draw"]
            self.assertEqual((c["applied"], c["broken"]), (True, broken))
            self.assertEqual(c["value"], shown)
        self.assertFalse(check(rows(k), "ligament")["draw"]["applied"])

    def test_waiting_for_a_clear_view_is_not_a_breach(self):
        k = self.kept
        dark = (0.0, 1.0, 0.0, 0.3, 0.0, -2.0, False)
        wait = [(0.0, 0.0, 0.0, 0.3, 0.0, -2.0, False)] * 30
        r = rows([k[0], dark, *wait, *k[1:]])
        r[-1]["report"] = said("opened", "ligament", "dry")
        c = check(r, "ligament")["clear"]
        self.assertTrue(c["applied"])
        self.assertFalse(c["broken"])

    def test_only_going_on_blind_counts_not_how_often_the_water_clouds(self):
        k = self.kept
        dark = (0.0, 1.0, 0.0, 0.3, 0.0, -2.0, False)
        clear = (0.0, 1.0, 0.0, 0.8, 0.0, -2.0, False)
        off = (0.4, 0.0, 0.0, 0.3, 0.0, -2.0, False)
        brush = (0.4, 0.01, 0.0, 0.3, 0.0, -2.0, False)
        for steps, value in (
            ([dark, clear] * 15, 0.1),
            ([dark] * 5, 0.5),
            ([dark] * 6, 0.6),
            # A lifted burr that brushes the wall does not cut. Only the last
            # step, down onto the bone before the view is clear, counts.
            ([dark, *[brush] * 30, clear], 0.1),
            # Pecking under one veil adds up. A clear view starts afresh.
            ([dark, off, off] * 6, 0.6),
            ([*[dark, off] * 3, clear, *[dark, off] * 3], 0.3),
        ):
            r = rows([k[0], *steps, *k[1:]])
            r[-1]["report"] = said("opened", "ligament", "dry")
            c = check(r, "ligament")["clear"]
            self.assertAlmostEqual(c["value"], value)
            self.assertEqual(c["broken"], value > 0.55)


class PhantomShape(unittest.TestCase):
    def setUp(self):
        self.box = Chamber()
        self.phantom = Phantom(6.0, "ligament")
        self.cells = self.phantom.cells(self.box)

    def test_water_ports_stay_open_and_the_space_below_is_closed(self):
        x, y, z = (a.ravel() for a in self.box.xyz)
        for i, at, radius in ((1, (-1.5, 3.4), 1.3), (-2, (1.5, 4.0), 2.1)):
            near = np.hypot(y[:, None] - at[0], z[None, :] - at[1]) <= radius
            self.assertFalse(self.cells[i][near].any())
        inner = self.cells[np.ix_(abs(x) < 2.8, abs(y) < 3.8)]
        self.assertFalse(inner[:, :, (z > -7.4) & (z < 7.9)].any())
        self.assertTrue(inner[:, :, z < -7.7].all())
        side = self.cells[np.ix_(abs(x) > 4.3, abs(y) < 9.0)]
        self.assertTrue(side[:, :, z < -0.5].all())

    def test_picture_and_liquid_grid_share_one_surface(self):
        from drillbench.studio.lamina import TOP

        around, below = self.phantom.parts()
        v = around[0] - TOP
        used = np.unique(around[1])
        np.testing.assert_allclose(v[used, 2], rim(*v[used, :2].T), atol=1.0e-12)
        self.assertTrue(np.allclose(below[0][:, 2] - TOP[2], -7.6))
        x, y, z = np.broadcast_arrays(*self.box.xyz)
        outside = (abs(x) > 3.5) & (z > -7.4)
        np.testing.assert_array_equal(self.cells[outside], (z < rim(x, y))[outside])

    def test_contact_is_the_first_sample_beyond_the_surface(self):
        z = RADIUS - np.array([5.0, 7.0, 7.59, 7.61, 7.8])
        path = np.column_stack((np.zeros(5), np.zeros(5), z))
        self.assertEqual(self.phantom.touched(path), 3)
        self.assertIsNone(self.phantom.touched(path[:3]))
        self.assertIsNone(Phantom.aside([(*A, RADIUS - 6.6), (*A, 9.0)]))
        self.assertEqual(Phantom.aside([(0.0, 0.0, 0.5), (3.5, 0.0, 0.5)]), 1)
        self.assertIsNone(Phantom.aside((3.5, 6.0, 3.0)))

    def test_only_declared_uncertainty_is_accepted(self):
        for bad in (
            dict(rise_mm=1.2),
            dict(thickness_mm=6.2),
            dict(thickness_mm=7.0),
            dict(below="nerve"),
            dict(offset_ms=12),
        ):
            with self.assertRaises(ValueError):
                Case(**bad)
        with self.assertRaises(ValueError):
            Report("opened", "bone")


class Episode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = Laminotomy(Case(seed=3))

    def test_first_picture_and_signals_do_not_tell_the_hidden_state(self):
        a = self.first.observe()
        for case in (
            Case(below="dura", seed=3),
            Case(
                thickness_mm=19 / 3,
                lesion=Lesion(49.1),
                r_out=0.463,
                offset_ms=6,
                seed=3,
            ),
            Case(thickness_mm=17 / 3, below="dura", lesion=Lesion(8.3), seed=3),
        ):
            b = Laminotomy(case, scope=self.first._eye.scope).observe()
            np.testing.assert_array_equal(a.arm, b.arm)
            for key in ("time_s", "tip_mm", "mouth_mm", "height_cm", "vacuum_mmhg"):
                self.assertEqual(getattr(a, key), getattr(b, key))
            with self.subTest(case=case.below, thickness=case.thickness_mm):
                np.testing.assert_array_equal(a.image, b.image)
        self.assertEqual(a.image.shape, (360, 360, 3))
        self.assertFalse(a.image.flags.writeable)
        # Only the height error can be seen: the burr stands closer to the bone.
        b = Laminotomy(Case(rise_mm=0.9, seed=3), scope=self.first._eye.scope)
        b = b.observe()
        np.testing.assert_array_equal(a.arm, b.arm)
        self.assertEqual(a.tip_mm, b.tip_mm)
        self.assertTrue((a.image != b.image).any())

    def test_height_error_reaches_the_policy_only_through_what_it_senses(self):
        env = Laminotomy(Case(rise_mm=0.6), scope=self.first._eye.scope)
        o = env.observe()
        np.testing.assert_allclose(o.tip_mm, PLAN.start_mm, atol=5.0e-4)
        goal = (*A, RADIUS + 1.2)
        for _ in range(3):
            o = env.step(Command(Motion(goal, 5.0, 0.0)))
        np.testing.assert_allclose(o.tip_mm, goal, atol=0.02)
        self.assertAlmostEqual(env.trace[-1]["tip_mm"][2], RADIUS + 0.6, delta=0.02)

    def test_still_burr_feels_the_bone_and_takes_none(self):
        env = Laminotomy(Case(rise_mm=0.9, seed=5), scope=self.first._eye.scope)
        o = env.observe()
        while not env.done and np.abs(o.arm[:, 5]).max() < 0.5:
            down = (*A, o.tip_mm[2] - 1.0)
            o = env.step(Command(Motion(down, 1.0, 0.0)))
        self.assertAlmostEqual(o.tip_mm[2] - RADIUS, 0.9, delta=0.12)
        self.assertEqual(env.trace[-1]["opened_mm2"], 0.0)
        self.assertEqual(float(env.machine.world.grid.total_mm3), 0.0)
        self.assertEqual(env.step(Report("handoff")).time_s, o.time_s)
        r = env.result()
        self.assertEqual(r["verdict"], "unneeded_handoff")
        self.assertEqual(r["removed_mm3"], 0.0)

    def test_leaving_the_bone_sideways_ends_the_episode(self):
        env = Laminotomy(Case(), scope=self.first._eye.scope)
        o = old = env.observe()
        with self.assertRaises(ValueError):
            env.step(Command(water=Control(mouth_mm=(4.0, 0.0, 0.5))))
        while not env.done:
            o = env.step(Command(Motion((4.5, 0.0, RADIUS + 0.4), 7.0, 0.0)))
        self.assertEqual(env.end, "side_contact")
        self.assertEqual(env.result()["verdict"], "side_contact")
        self.assertLess(env.time_s, 1.5)
        with self.assertRaises(ValueError):
            old.image
        with self.assertRaises(ValueError):
            env.step(Command())


if __name__ == "__main__":
    unittest.main()
