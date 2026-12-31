"""Optional mechanical occlusion of Wound faces on a pressure-driven grid.

The original Wound and PressureFlow paths remain available unchanged. Only
connected exposed sources see a load. Neither the circuit nor the projection
can reinject a sealed part of a port through its open neighbours.
"""

import math

import numpy as np

from ..engine import wp
from .hydraulics import Bleeding
from .pressure_flow import PressureFlow, carrier_interval
from .wax import Face, Film, Wax
from .wound import Wound


def leak_model(lesion, wall_mm2, lumen_fraction):
    """One porous conductance per mm², and one shared channel resistance."""
    if not math.isfinite(wall_mm2) or wall_mm2 < 0 or not 0 <= lumen_fraction <= 1:
        raise ValueError("Invalid open source area")
    return Bleeding(
        lesion.pressure_mmhg,
        lesion.k * wall_mm2,
        lumen_fraction / lesion.resistance if lesion.vein else 0.0,
    )


@wp.kernel
def _distribute(
    cells: wp.array(dtype=wp.vec3i),
    ratios: wp.array(dtype=wp.vec3),
    target: wp.array3d(dtype=wp.vec3),
):
    # A single thread writes the vector even at an inside corner.
    n = wp.tid()
    p = cells[n]
    i, j, k = p[0], p[1], p[2]
    u = target[i, j, k]
    for d in range(3):
        u[d] = u[d] * ratios[n][d]
    target[i, j, k] = u


class _Ports:
    """One row for each MAC face. Face signs, not tools, determine ownership."""

    def __init__(self, water):
        codes = water.ports.numpy()
        a = np.abs(codes)
        index = np.argwhere((a == 5) | (a == 6))
        signed = codes[tuple(index.T)]
        self.channel = abs(signed) == 6
        self.faces = []
        for (x, y, z, d), v in zip(index, signed, strict=True):
            q = [x, y, z]
            if v > 0:
                q[d] += 1
            self.faces.append(Face(tuple(q), -(d + 1) if v > 0 else d + 1))
        cells, inv = np.unique(index[:, :3], axis=0, return_inverse=True)
        self.cells = cells.astype(np.int32)
        self.entries = (inv.ravel(), index[:, 3])
        self.h2 = water.box.pitch**2

    def distribution(self, film, lesion):
        f = np.array([film.open_fraction(q) for q in self.faces])
        wall = f[~self.channel].sum()
        n = int(self.channel.sum())
        vein = f[self.channel].sum()
        model = leak_model(lesion, wall * self.h2, vein / n if n else 0.0)
        if np.all(f == 1):
            return model, None
        # The base driver divides each source by its whole face count N.
        # Multiplying that velocity by N*f/sum(f) yields the required split.
        scale = np.zeros_like(f)
        for group, total in ((self.channel, vein), (~self.channel, wall)):
            if total:
                scale[group] = f[group] * (group.sum() / total)
        weights = np.ones((len(self.cells), 3), np.float32)
        weights[self.entries] = scale
        return model, weights


class WaxWound(Wound):
    """Same tagging and geometric areas as Wound, with a local seal on 5 and 6."""

    def __init__(self, water, *args, wax=Wax(), **kwargs):
        if not isinstance(water, WaxFlow):
            raise TypeError("Use WaxFlow to impose the same seal in the liquid")
        super().__init__(water, *args, **kwargs)
        self.film = Film(water.box, wax)
        self._revision = None
        self._stamp = None
        self._weights = None

    @property
    def model(self):
        if not self.film.faces:
            self._weights = None
            return super().model
        f = self.water
        key = (f.revision, self.film.version)
        if self._stamp != key:
            if f.revision != self._revision:
                self._ports = _Ports(f)
                self._revision = f.revision
            model, ratios = self._ports.distribution(self.film, self.lesion)
            self._weights = None
            if ratios is not None:
                self._weights = (
                    wp.array(self._ports.cells, dtype=wp.vec3i, device=f.device),
                    wp.array(ratios, dtype=wp.vec3, device=f.device),
                )
            self._model = model if ratios is not None else super().model
            self._stamp = key
        return self._model

    @property
    def latent_ml_min(self):
        """A destructive pressure-release test on an independent copy."""
        model = self.model
        if self._weights is None:
            return sum(model.flows(0))
        probe = self.film.copy()
        probe.lift()
        probe.load(self.lesion.pressure_mmhg, exposed=self._ports.faces)
        unloaded, _ = self._ports.distribution(probe, self.lesion)
        return sum(unloaded.flows(0))


class WaxFlow(PressureFlow):
    """Install the local split after rate assignment, before transport."""

    _wound = None

    def geometry(self, stock, pose, *, sources=None):
        previous = self.revision
        super().geometry(stock, pose, sources=sources)
        if self.revision != previous:
            self._wound = sources if isinstance(sources, WaxWound) else None
            if self._wound is not None and stock is not None and self._wound.film.faces:
                self._wound.film.recut(stock)

    def drive(self, feed, source=None, *, dt=None):
        w = self._wound
        if w is None:
            return super().drive(feed, source or Bleeding(), dt=dt)
        model = w.model
        if source is not None and source != model:
            raise ValueError("Source and film must describe the same opening")
        if w._weights is not None:
            # A pressure drop within this step can tear the unsupported seal.
            # Predict once with intact patches, then solve with any newly open
            # area. Only the accepted step reaches the liquid and blood ledgers.
            limit = carrier_interval(self.box)
            dt = limit if dt is None else dt
            if self.air or not 0 < dt <= limit + 1.0e-12:
                raise ValueError("Invalid pressure step")
            trial = self.circuit.step(
                self.pressure, dt, feed, model, open_fraction=self.open_fraction
            )
            head = max(
                0.0, model.pressure_mmhg - min(self.pressure, trial.pressure_mmhg)
            )
            if w.film.load(head, exposed=w._ports.faces):
                model = w.model
        return super().drive(feed, model, dt=dt)

    def _transport(self, travel, cold):
        if self._wound is not None and self._wound._weights is not None:
            cells, ratios = self._wound._weights
            self._launch(_distribute, cells, ratios, self.target, shape=len(cells))
        super()._transport(travel, cold)
