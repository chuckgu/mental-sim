"""An interchangeable, hidden tissue backing for dimensional contact experiments.

The top surface belongs to the moving insert. The fixture is registered
once, after incision and probe placement. It is not an anatomical atlas.
"""

from dataclasses import dataclass
import numpy as np

from .bioheat import disk
from .coagulation import Ring
from .current import Chamber
from .lamina import Lamina
from .thermometry import Tissue as T

# Assumptions (mm). The upper shoulder closes the underside of the sheet
# without changing the free fluid boundary between different root positions.
SHOULDER = -7.0
EXTENSION = 6.0
SLEEVE = 0.4
SHELL = 0.5


def _backing(x, y, z):
    return (abs(x) <= 4.7) & (abs(y) <= 4.3) & (z < SHOULDER)


def support(box):
    return _backing(*box.xyz)


def _embed(labels, backing, x, y, z, gap, origin):
    # The tube axes of Patch.under_window run along -chamber X.
    # Extend the analytic radii into the backing. The spinal fluid on
    # the inside of the sheath is approximated by stationary water.
    y_d = 1.52 - 0.09 * np.sin(x / 2)
    r_d = 1.0 + 0.025 * np.cos(x)
    r = np.sqrt(((y - y_d) / 2.14) ** 2 + ((z + 10.78) / 2.18) ** 2) / r_d
    labels[backing & (r <= 1.0)] = T.DURA
    labels[backing & (r < 1.0 - SLEEVE / 2.18)] = T.WATER

    # Translation only. Place the nerve below the first vascular end.
    a, b, c = origin

    def centre(u):
        return (
            -2.13 - 0.073 * u - 0.1 * np.sin(u),
            -8.97 - 0.08 * np.sin(0.7 * u),
            0.61 * (1.0 - 0.09 * np.sin(0.8 * u)),
        )

    yn, zn, rn = centre(x)
    y0, z0, r0 = centre(a)
    yn += b - y0
    zn += c - gap - z0 - r0
    nerve = backing & ((y - yn) ** 2 + (z - zn) ** 2 <= rn**2)
    if np.any(nerve & (labels != T.FAT)):
        raise ValueError("Overlapping nerve and sheath")
    labels[nerve] = T.NERVE


@dataclass(frozen=True, slots=True)
class Load:
    tissue: np.ndarray
    liquid: np.ndarray
    cover: np.ndarray


@dataclass(frozen=True, slots=True)
class Fixture:
    box: Chamber
    stock: np.ndarray
    sheet: np.ndarray
    labels: np.ndarray
    pad: int
    ring: Ring
    gap_mm: float
    grid_gap_mm: float
    z: np.ndarray

    @classmethod
    def make(cls, box, stock, sheet, sites, gap_mm):
        if not 2 / 3 <= gap_mm <= 3.0 or any(
            m.shape != box.shape or m.dtype != np.bool_ for m in (stock, sheet)
        ):
            raise ValueError("Unsupported nerve depth or masking grid")
        if np.any(stock & (sheet | support(box))):
            raise ValueError("Laminar stock intersects the insert")
        h = box.pitch
        pad = round(EXTENSION / h)
        x, y, _ = box.xyz
        z = box.lower[2] + (np.arange(-pad, box.shape[2]) - 0.5) * h
        labels = np.zeros((*box.shape[:2], len(z)), np.int32)
        backing = _backing(x, y, z)
        labels[backing] = T.FAT
        ring = Ring.map(box, sheet, sites)
        # Nominal distance is from the face at the tagged cut end to
        # the top of the ideal cylinder, before discretization.
        xyz = box.lower + h * (ring.indices[0] - [0.5, 0.5, 0.0])
        origin = np.average(xyz, axis=0, weights=ring.weights[0])
        _embed(labels, backing, x, y, z, gap_mm, origin)
        bone = Lamina()
        cortex = (z[pad:] > -bone.shell) | (z[pad:] < (-bone.thickness + bone.shell))
        upper = labels[:, :, pad:]
        upper[stock & cortex] = T.CORTICAL
        upper[stock & ~cortex] = T.CANCELLOUS
        upper[sheet] = T.LIGAMENT
        idx = ring.indices[ring.weights > 0]
        upper[tuple(idx.T)] = T.VESSEL
        i = int(np.argmin(abs(x.ravel() - origin[0])))
        j = int(np.argmin(abs(y.ravel() - origin[1])))
        line = np.flatnonzero(labels[i, j, :] == T.NERVE)
        if not line.size:
            raise ValueError("Nerve not resolved")
        depth = float(origin[2] - z[line[-1]] - 0.5 * h)
        labels.flags.writeable = False
        return cls(
            box, stock.copy(), sheet.copy(), labels, pad, ring, float(gap_mm), depth, z
        )

    def load(self, contact, tip, wet):
        """Project an effective disk onto existing ligament columns only.

        Do not transmit through a liquid gap or reappear in deeper tissue.
        Place the rest of the electrical energy in a *wet* saline shell.
        """
        if (
            contact.mode != "probe"
            or contact.radius_mm != tip.radius_mm
            or wet.shape != self.box.shape
            or wet.dtype != np.bool_
            or np.any(wet & (self.labels[:, :, self.pad :] != 0))
        ):
            raise ValueError("Invalid probe or wet mask")
        x, y, z = self.box.xyz
        h = self.box.pitch
        a, b, c = contact.tip_mm
        r = tip.radius_mm
        area = disk(x.ravel() - a, y.ravel() - b, h, r)
        area[area < 1.0e-12] = 0.0
        peak = (
            self.pad + self.sheet.shape[2] - 1 - self.sheet[:, :, ::-1].argmax(axis=2)
        )
        top = self.z[peak] + 0.5 * h
        reach = self.sheet.any(axis=2) & (c >= top) & (c - top <= r + 0.5 * h)
        area *= reach
        if area.sum() == 0.0:
            raise ValueError("No conducting contact")
        mask = np.zeros(self.labels.shape)
        i, j = np.nonzero(area > 0.0)
        mask[i, j, peak[i, j]] = area[i, j]
        below = peak[:, :, None] - np.arange(len(self.z))
        connected = np.logical_and.accumulate(
            ((below < 0) | (self.labels >= int(T.VESSEL)))[:, :, ::-1], axis=-1
        )[:, :, ::-1]
        tissue = area[:, :, None] * np.exp(
            -np.maximum(0, below) * h / tip.penetration_mm
        )
        tissue *= connected & (below >= 0)
        # Only the portion of the submerged sphere facing the tissue.
        distance = np.sqrt((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) - r
        liq = (
            wet
            & (distance >= -1.0e-10)
            & (distance < SHELL)
            & (z <= c)
            & (z >= SHOULDER)
        )
        fluid = liq * np.maximum(0.0, 1.0 - distance / SHELL)
        if not (fluid.sum() > 0.0 and tissue.sum() > 0.0):
            raise ValueError("Missing tissue or saline contact")
        return Load(tissue / tissue.sum(), fluid / fluid.sum(), mask)
