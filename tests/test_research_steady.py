"""The books of the liquid stay closed however long an operation takes."""

from types import SimpleNamespace
import unittest

import numpy as np

from drillbench.studio.blood import Blood
from drillbench.studio.current import FREE, Boundary, Chamber
from drillbench.studio.hydraulics import Supply
from drillbench.studio.laminotomy_four import _Flow as Breathing
from drillbench.studio.laminotomy_three import _Flow as Waxed
from drillbench.studio.pressure_flow import PressureFlow, controlled
from drillbench.studio.sheath import JetFlow, from_lens
from drillbench.studio.steady import EVERY_S, SETTLE_S, Settling, Steady
from drillbench.studio.wax_flow import WaxFlow

EMPTY = Boundary(tip=(0, 0, 17), irrigation=0)
OPEN = Boundary(tip=(0, 0, 17), irrigation=0, mouth=(2.0, 0.0, 2.0))
FEED = Supply(height_cm=50.0, vacuum_mmhg=-80.0)


class Even(Steady, PressureFlow):
    pass


class Faces:
    """Stands in for the projection. It keeps the rates at the ports as they are."""

    areas = np.array([9, 81, 154, 9, 4042, 77, 1])
    scale = 0.06 / 9.0  # mL/min through a cell at 1 mm/s

    def _told(self, requested, dt):
        return requested

    def advance(self, flow):
        rates = np.array([-flow.inlet, flow.outlet, flow.suction, flow.storage])
        rates = np.r_[rates, -flow.wall, -flow.vein]
        cells = self.areas[1:] * self.scale
        faces = (self._told(rates, flow.dt_s) / cells).astype(np.float32)
        self.outward = faces.astype(float) * cells


class Booked(Steady, Faces):
    pass


def slip(f, flow):
    """Liquid that a step lets out beyond what the circuit books, in mL."""
    net = f.outward.sum() - f.outward[3] + flow.storage
    return net * flow.dt_s / 60.0


class Ports(unittest.TestCase):
    def test_a_steady_flow_does_not_add_up_what_32_bits_cannot_hold(self):
        # Always the same rates, so always the same error.
        rates = dict(inlet=439.7, suction=194.9, storage=0.0, wall=0.11, vein=2.73)
        out = rates["inlet"] + rates["wall"] + rates["vein"] - rates["suction"]
        flow = SimpleNamespace(**rates, outlet=out, dt_s=0.001)
        gone = []
        for f in (Faces(), Booked()):
            total = most = 0.0
            for _ in range(20_000):
                f.advance(flow)
                total += slip(f, flow)
                most = max(most, abs(total))
            gone.append(most)
        self.assertGreater(gone[0], 1.0e-6)
        self.assertLess(gone[1], 1.0e-9)

    def test_the_water_does_not_notice(self):
        plain, even = PressureFlow(), Even()
        total, most = 0.0, 0.0
        for f in (plain, even):
            f.geometry(None, OPEN)
            for _ in range(40):
                flow = f.drive(FEED)
                if f is even:
                    total += slip(f, flow)
                    most = max(most, abs(total))
            self.assertLess(f.flux_error, 1.0e-6)
        self.assertAlmostEqual(even.slip_ml, total, delta=1.0e-15)
        step = np.abs(even.request).max() * 2.0**-24 * 0.001 / 60.0
        self.assertLess(most, 4.0 * step)
        a, b = plain.face.numpy(), even.face.numpy()
        self.assertLess(np.abs(a - b).max(), 1.0e-4 * np.abs(a).max())

    def test_a_small_flow_takes_its_time_to_give_back_what_a_large_one_let_in(self):
        """As when both valves shut while hardly any pressure is left."""
        f = Even()
        f.geometry(None, OPEN)
        f.advance(controlled(20.0, 0.001))
        f.slip_ml = owed = 1.0e-9  # 0.06 mL/min in this step, 3 millionths
        left = []
        for _ in range(12):
            f.advance(controlled(20.0, 0.001))
            self.assertLess(f.flux_error, 1.0e-6)
            left.append(f.slip_ml)
        self.assertGreater(left[0], 0.7 * owed)
        self.assertLess(abs(left[-1]), 0.05 * owed)

    def test_nothing_is_forced_through_a_shut_port(self):
        f = Even()
        f.geometry(None, EMPTY)
        f.slip_ml = 1.0e-9
        f.advance(controlled(0, 0.001))
        self.assertEqual(np.abs(f.outward).max(), 0.0)

    def test_the_long_tasks_use_it(self):
        for kind, base in ((Waxed, WaxFlow), (Breathing, JetFlow)):
            order = kind.__mro__
            self.assertLess(order.index(Steady), order.index(base))
            self.assertIs(kind._told, Steady._told)
        f = Breathing(Chamber(1 / 3), jet=from_lens())
        self.assertNotEqual(f.engine, JetFlow.engine)


class Cells(unittest.TestCase):
    def leaking(self, kind, seconds, rate=0.2, dt=0.02):
        """Still water, but one face lets a little through, as a pressure would
        that was not solved to the end. One cell loses what the next one gains."""
        f = PressureFlow(Chamber(1 / 3))
        f.geometry(None, EMPTY)
        f.advance(controlled(0, 0.001))
        b = kind(f)
        i, j, k = 12, 12, 12
        c = np.where(f.kind.numpy() == FREE, 0.25, 0.0)
        c[i - 3 : i + 4, j - 3 : j + 4, k - 3 : k + 4] = 0.75
        b.seed(c)
        face = np.zeros((*f.box.shape, 3), np.float32)
        face[i, j, k, 0] = rate * f.box.pitch
        f.face.assign(face)
        f.last_dt = dt
        for _ in range(round(seconds / dt)):
            b.advance(dt)
        return b, b.volume.numpy()[i : i + 2, j, k]

    def test_a_cell_keeps_close_to_its_volume(self):
        _, (less, more) = self.leaking(Blood, 4.0)
        self.assertAlmostEqual(less, 0.2, places=5)
        self.assertAlmostEqual(more, 1.8, places=5)
        b, (less, more) = self.leaking(Settling, 4.0)
        # Ten settlements a second pull it back as fast as it is pushed away.
        n = round(4.0 / EVERY_S)
        kept = 1.0 - EVERY_S / SETTLE_S
        off = 0.2 * EVERY_S * sum(kept**q for q in range(1, n + 1))
        self.assertAlmostEqual(1.0 - less, off, places=5)
        self.assertAlmostEqual(more - 1.0, off, places=5)
        self.assertLess(b.drift, 0.21)

    def test_no_blood_is_made_or_lost(self):
        for kind in (Blood, Settling):
            b, _ = self.leaking(kind, 3.0)
            r = b.report()
            self.assertLess(r.relative, 1.0e-12)
            self.assertLess(r.volume_error, 1.0e-9)
            self.assertTrue(0.0 <= r.min_c <= r.max_c <= 0.75 + 1.0e-12)
            total = r.liquid_ml + r.storage_ml
            self.assertAlmostEqual(total, r.initial_ml, places=12)

    def test_water_at_rest_is_left_alone(self):
        b, _ = self.leaking(Settling, 1.0, rate=0.0)
        r = b.report()
        self.assertEqual((r.displaced_ml, r.returned_ml, b.drift), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
