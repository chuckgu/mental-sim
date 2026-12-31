"""Keeps the books of the liquid closed over a long operation.

Two small errors add up with time. The pressure is solved until no cell gains or
loses its own volume within a second, and what is left over stays in the cell. And
the rates of the ports are stored with 32 bits, so that what flows in and what flows
out differ by a few parts in a hundred million. In a minute neither matters. In two
minutes and a half, with a strong vein open, one cell had lost nine tenths of its
volume and the total was off by more than the millionth that `Blood.report` allows.

Here a cell settles with the compliant part of the circuit, as a cell does that the
burr uncovers, and what rounding let in or out goes back in the next step. The
circuit does not notice, and the velocities change by millionths of the largest.
When the valves shut, the next flow is much smaller than the one that was rounded.
It then takes several steps to give everything back.
"""

import numpy as np

from ..engine import wp
from .blood import Blood, _add
from .current import FREE

EVERY_S = 0.1  # between two settlements, less than the water needs through the view
SETTLE_S = 1.0  # in which a cell makes up for most of what it is off
AT_ONCE = 5.0e-7  # of the largest flow, half of what `PressureFlow` may be off


class Steady:
    """In front of a `PressureFlow`. Gives back what rounding let in or out."""

    slip_ml = 0.0  # more has left the liquid than the circuit knows of

    def _told(self, requested, dt):
        told = super()._told(requested, dt).copy()
        port = int(np.argmax(np.abs(told[:3])))  # the largest hardly notices
        if told[port]:
            most = AT_ONCE * float(np.abs(requested).max())
            told[port] -= min(most, max(-most, self.slip_ml * 60.0 / dt))
        return told

    def advance(self, flow):
        super().advance(flow)
        # The storage is booked as it was measured, the others as the circuit said.
        net = float(self.outward.sum() - self.outward[3]) + flow.storage
        self.slip_ml += net * flow.dt_s / 60.0


@wp.kernel
def _settle(
    kind: wp.array3d(dtype=int),
    share: wp.float64,
    buffer: wp.float64,
    c: wp.array3d(dtype=wp.float64),
    v: wp.array3d(dtype=wp.float64),
    ledger: wp.array(dtype=wp.int64),
):
    i, j, k = wp.tid()
    if kind[i, j, k] != FREE:
        return
    zero = wp.float64(0.0)
    before = v[i, j, k]
    over = share * (before - wp.float64(1.0))
    if over > zero:
        # The slots of a cell that is covered: blood, then liquid.
        _add(ledger, 7, over * c[i, j, k])
        _add(ledger, 9, over)
        v[i, j, k] = before - over
    elif over < zero:
        # Those of a cell that is uncovered. Its share of blood is that of the store.
        _add(ledger, 8, -over * buffer)
        _add(ledger, 10, -over)
        after = before - over
        c[i, j, k] = (before * c[i, j, k] - over * buffer) / after
        v[i, j, k] = after


class Settling(Blood):
    """Blood in cells that keep close to their own volume."""

    def __init__(self, water, **settings):
        super().__init__(water, **settings)
        self.waited = 0.0

    def _run(self, n):
        super()._run(n)
        # The ledger of this interval is still open.
        f = self.water
        self.waited += f.last_dt
        if self.waited > EVERY_S - 1.0e-9:
            share = wp.float64(min(1.0, self.waited / SETTLE_S))
            buffer = wp.float64(self.stored / self.capacity)
            book = self.concentration, self.volume, self.ledger
            f._launch(_settle, f.kind, share, buffer, *book)
            self.waited = 0.0
