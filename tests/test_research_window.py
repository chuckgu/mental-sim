"""Synthetic access, exposed vessel faces and a single saline blood ledger."""

from unittest import TestCase
import numpy as np

from drillbench.studio.current import Chamber, FREE
from drillbench.studio.ligament import Contact, Insert, SITE_Z
from drillbench.studio.window import Access, prepare, outline, ChamberInsert, MAX_SPEED
from drillbench.studio.hydraulics import Supply


class Window(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = prepare()

    def test_preparation_requires_a_real_withdrawn_cut(self):
        f = self.fixture
        self.assertGreater(f.gap_mm, 0.88)
        self.assertTrue(f.report["complete"])
        self.assertGreater(f.report["through_s"], 0.0)
        self.assertGreater(f.report["removed_mm3"], 100.0)
        self.assertEqual(f.report["alarm_s"], 0.0)
        self.assertLess(f.report["volume_error_mm3"], 1.0e-6)
        self.assertGreater(f.report["exit_mm"][2], 1.65)
        self.assertGreater(abs(f.report["exit_mm"][0]), 3.0)
        self.assertFalse(f.stock.flags.writeable)
        x, y, z = f.box.xyz
        block = f.stock | ((abs(x) < 0.01) & (abs(y) < 0.01) & (abs(z + 5) < 0.3))
        with self.assertRaises(ValueError):
            Access(f.box, block, f.report)

    def test_deformed_upper_surface_obeys_the_cut(self):
        w = Insert()
        b = Chamber()
        x, y, z = b.xyz
        raw = outline(b, w)
        centre = (abs(x) < 0.1) & (abs(y) < 0.1) & (abs(z + 6.85) < 0.1)
        self.assertTrue(raw[centre].all())
        for yp in np.linspace(-1.65, 1.65, 275):
            w.step(Contact((0.0, float(yp), SITE_Z), "blade"), 0.002)
        mask = outline(b, w)
        self.assertFalse(mask[centre].any())
        self.assertGreater(mask.sum(), 50)
        self.assertFalse(np.any(self.fixture.stock & mask))

    def test_disallow_motion_and_swap_at_depth(self):
        w = ChamberInsert(self.fixture)
        here = w.current
        for p in (
            (0, 0, SITE_Z),
            (2.0, 0, 1.5),
            (0, 0, here.tip_mm[-1] - 1.1 * MAX_SPEED * 0.001),
        ):
            with self.assertRaises(ValueError):
                w.move(Contact(p, "sham"))
        self.assertEqual(w.current, here)

    def test_cut_injection_and_matched_unpowered_control(self):
        # A short segment starts in place, without passing through stock.
        f = self.fixture
        for mode in ("sham", "blade"):
            with self.subTest(mode=mode):
                a = Contact((0.0, -1.65, SITE_Z + 0.10), mode)
                w = ChamberInsert(f, initial=a)
                for y in np.linspace(-1.65, -1.08, 101):
                    w.move(Contact((0.0, float(y), SITE_Z + 0.10), mode))
                if mode == "blade":
                    with self.assertRaises(ValueError):
                        w.move(Contact((0.0, -1.08, SITE_Z + 0.10), "probe"))
                for z in np.linspace(SITE_Z + 0.1, SITE_Z + 0.6, 64):
                    w.move(Contact((0.0, -1.08, float(z)), mode))
                w.move(w.current, Supply(50.0, -20.0))
                data = w.report()
                self.assertEqual(data["legacy_issued"], 0.0)
                self.assertEqual(data["gaps"], int(mode == "blade"))
                self.assertLessEqual(data["network_balance"], 1.0e-10)
                self.assertLessEqual(data["water_error"], 1.0e-6)
                self.assertLessEqual(data["blood_error"], 1.0e-6)
                self.assertLessEqual(data["volume_error"], 1.0e-6)
                self.assertLessEqual(data["supply_error"], 1.0e-6)
                self.assertEqual(data["right_ml"], 0.0)
                if mode == "blade":
                    self.assertGreater(data["left_ml"], 0.0)
                    self.assertGreater(data["blood_ml"], 0.0)
                    self.assertGreaterEqual(data["liquid_ml"], 0.0)
                    self.assertEqual(w.water.areas[5:].tolist(), [1, 0])
                    q = np.argwhere(w.water.ports.numpy()[..., 2] == -5)[0]
                    self.assertEqual(w.water.kind.numpy()[tuple(q + [0, 0, 1])], FREE)
                    self.assertGreater(data["rgb"][0], data["rgb"][1])
                else:
                    self.assertEqual(data["blood_ml"], 0.0)
                    self.assertEqual(data["rgb"], (1.0, 1.0, 1.0))

    def test_full_matched_paths_exchange_only_above_the_block(self):
        from scripts.research.insert_balance import programme
        from drillbench.studio.window import PARK_Z
        import math

        for cut in (False, True):
            seq = list(programme(cut, 0.001))
            self.assertEqual(len(seq), 5750)
            self.assertEqual(sum(stop for _, _, stop in seq), 8)
            self.assertEqual(seq[0][1].mode, "blade" if cut else "sham")
            self.assertEqual(seq[-1][1].mode, "probe")
            for (_, prev, _), (_, next_tip, _) in zip(seq, seq[1:]):
                self.assertLessEqual(
                    math.dist(prev.tip_mm, next_tip.tip_mm), 0.001 * MAX_SPEED + 1.0e-9
                )
                if prev.mode != next_tip.mode:
                    self.assertEqual(min(prev.tip_mm[2], next_tip.tip_mm[2]), PARK_Z)
        with self.assertRaises(ValueError):
            list(programme(False, 0.02))
