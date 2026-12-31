"""Exposed porous walls and one cut channel in the synthetic posterior arch."""

from dataclasses import dataclass
import math
import numpy as np

from ..engine import wp
from .capacity import Inlet
from .current import FREE, STOCK
from .cut import Layer
from .hydraulics import Bleeding


@dataclass(frozen=True, slots=True)
class Lesion:
    """Gauge mmHg, mL/min/mm²/mmHg, mmHg/(mL/min). Hidden from controllers."""

    pressure_mmhg: float = 28.0
    k: float = 1e-4
    resistance: float = 10.0
    vein: bool = True

    def __post_init__(self):
        if (
            not all(
                math.isfinite(v) and v >= 0
                for v in (self.pressure_mmhg, self.k, self.resistance)
            )
            or self.resistance == 0
            or type(self.vein) is not bool
        ):
            raise ValueError("Invalid exposure model")


@wp.kernel
def _tag(
    kind: wp.array3d(dtype=int),
    reference: wp.array3d(dtype=int),
    lumen: wp.array3d(dtype=int),
    port: wp.array3d(dtype=wp.vec3i),
    count: wp.array(dtype=int),
):
    i, j, k = wp.tid()
    if i + 1 == kind.shape[0] or j + 1 == kind.shape[1] or k + 1 == kind.shape[2]:
        return
    x = kind[i, j, k]
    code = port[i, j, k]
    # A disconnected pocket has no return path to the main compartment.
    if code[2] == 3 and x != FREE:
        code[2] = 0
        wp.atomic_sub(count, 3, 1)
    old = reference[i, j, k]
    # 1 = original stock, 2 = original cancellous stock. Only a newly
    # cut liquid cell can expose a neighbouring wall. Ignore natural edges.
    if old > 0 and (x == FREE or x == STOCK):
        for d in range(3):
            q = wp.vec3i(i, j, k)
            q[d] += 1
            other = kind[q[0], q[1], q[2]]
            r = reference[q[0], q[1], q[2]]
            if x == FREE and other == STOCK and r == 2:
                channel = 5
                if d == 0 and lumen[i, j, k] == 1:
                    channel = 6
                code[d] = channel
                wp.atomic_add(count, channel, 1)
            elif x == STOCK and old == 2 and other == FREE and r > 0:
                code[d] = -5
                wp.atomic_add(count, 5, 1)
    port[i, j, k] = code


class Wound:
    """Boundary area in contact with the connected saline at the current cut.

    One assumed +X transverse channel starts 1.5 mm off axis, at a depth
    of 19/6 mm. The square section is 1/3 mm on a side in physical space.
    The remaining cut wall, excluding that opening, feeds diffuse flow.
    """

    @classmethod
    def from_tape(cls, water, tape, lesion=Lesion(), *, inlet=None, **more):
        grid = tape.trial.world.grid
        mapping = water.box.index_map(grid)
        block = tape.solid(0, fluid=True)[mapping]
        tissue = block & (grid.layers[mapping] == Layer.TRABECULAR)
        return cls(water, block, tissue, lesion, inlet=inlet, **more)

    def __init__(self, water, stock, tissue, lesion=Lesion(), *, inlet=None):
        self.water = water
        self.lesion = lesion
        self.inlet = Inlet(water) if inlet is None else inlet
        if (
            stock.shape != water.box.shape
            or tissue.shape != stock.shape
            or np.any(tissue & ~stock)
            or self.inlet.water is not water
        ):
            raise ValueError("Inconsistent fixture masks")
        channel = self._channel(water.box)
        self.channel = wp.array(
            channel.astype(np.int32), dtype=int, device=water.device
        )
        self.reference = wp.array(
            stock.astype(np.int32) + tissue, dtype=int, device=water.device
        )

    def _channel(self, box):
        """Cells of the vein, whether or not it has been opened."""
        x, y, z = box.xyz
        return (
            self.lesion.vein
            & (x + 0.5 * box.pitch >= 1.5 - 1e-6)
            & (abs(y) < 1 / 6)
            & (abs(z + 19 / 6) < 1 / 6)
        )

    def tag(self, water):
        if self.water is not water:
            raise ValueError("Source belongs to another grid")
        self.inlet.refresh()
        water._launch(
            _tag,
            self.inlet.kind,
            self.reference,
            self.channel,
            water.ports,
            water.tally,
        )

    @property
    def area_mm2(self):
        return int(self.water.areas[5]) * self.water.box.pitch**2

    @property
    def lumen_mm2(self):
        return int(self.water.areas[6]) * self.water.box.pitch**2

    @property
    def lumen(self):
        return bool(self.water.areas[6])

    @property
    def model(self):
        p = self.lesion
        return Bleeding(
            p.pressure_mmhg,
            p.k * self.area_mm2,
            1 / p.resistance if self.lumen else 0.0,
        )
