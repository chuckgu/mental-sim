"""Hydraulic coupling of the cuttable v0.13 insert to a pressure-driven bath."""

from dataclasses import dataclass
import math
import numpy as np

from ..layers.patch import Patch
from ..layers.physics import Circuit as Branches, Tissue
from .hydraulics import Bleeding

# Fixture placement in chamber mm. The local seam runs along chamber +Y.
BASE_Z = -7.25
SITE_Z = BASE_Z + 0.55
# Assumed test-head pressure and conversion from the dimensionless insert
# network to mL/(min mmHg). These are not ligament material measurements.
HEAD = 28.0
SCALE = 0.1


@dataclass(frozen=True, slots=True)
class Contact:
    tip_mm: tuple
    mode: str

    def __post_init__(self):
        if (
            self.mode not in ("blade", "sham", "probe")
            or type(self.tip_mm) is not tuple
            or len(self.tip_mm) != 3
            or any(not math.isfinite(x) for x in self.tip_mm)
        ):
            raise ValueError("Invalid insert contact")

    @property
    def radius_mm(self):
        return 0.88 if self.mode == "probe" else 0.105


def chamber(x):
    return np.stack((-x[..., 1], x[..., 0], BASE_Z + x[..., 2]), axis=-1)


class OpenEnds(Branches):
    """Keep the Y-graph Kirchhoff solve. The 3D bath alone receives the flux."""

    def step(self, w, dt, rinse):
        gap = w.active[self.patch.pipe_index] == 0
        if np.any(gap & ~self.gap):
            self.gap |= gap
            self.solve()


class Insert:
    def __init__(self):
        p = Patch.under_window()
        self.tissue = Tissue(p)
        self.tissue.circuit = OpenEnds(p)
        # Two distinct supply-side ends can open across the predefined seam.
        edges = p.pipes[np.isin(p.pipe_index, p.seams)]
        if edges.shape != (2, 2):
            raise ValueError("Unrecognised vessel graph")
        high = np.argmax(p.rest[p.ports[edges], 1], axis=1)
        connected = edges[np.arange(2), high]
        order = np.argsort(p.rest[p.ports[connected], 0])
        self.feed = connected[order]
        self.gaps = np.flatnonzero(np.isin(p.pipe_index, p.seams))[order]

    @property
    def cut(self):
        return self.tissue.circuit.gap[self.gaps]

    def expose(self, enabled):
        """Close a covered port at the network boundary, then solve again."""
        c = self.tissue.circuit
        seal = 1.0 - np.asarray(enabled, dtype=float)
        if seal.shape != (2,) or not np.all((seal == 0.0) | (seal == 1.0)):
            raise ValueError("Expected one contact gate per branch")
        if np.any(seal != c.seal[self.feed]):
            c.seal[self.feed] = seal
            c.solve()

    def step(self, contact, dt):
        x, y, z = contact.tip_mm
        reaction = self.tissue.step((y, -x, z - BASE_Z), contact.mode, dt)
        return (-reaction[1], reaction[0], reaction[2])

    @property
    def released_paths(self):
        return int(self.tissue.circuit.gap.sum())

    @property
    def sites(self):
        return chamber(self.tissue.q[self.tissue.p.ports[self.feed]])

    @property
    def conductance(self):
        c = self.tissue.circuit
        values = c.out[self.feed]
        if abs(values.sum() - c.rate) > 1.0e-10:
            raise RuntimeError("Unrouted vascular flow")
        return SCALE * values

    def outlets(self):
        return Bleeding(HEAD, *map(float, self.conductance))
