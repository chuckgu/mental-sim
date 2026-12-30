"""Synthetic wet lamina task. Reuse accepted M1 /2 intervals without changing M1."""

from dataclasses import dataclass

import numpy as np

from .cut import PHASE_INTERFACE
from .lamina import Experiment
from .sweep import DT, Trial, path, run_path


PROJECTED = "atlas-l4-saline/2"
ENGINE = "atlas-l4-saline/3"
TASK = "l4-lavage/1"
EXTRA_MM = 0.1


def route(case):
    for i, phase, k, delta, rate in path(case):
        if phase == "layer" and i == case.passes:
            delta -= EXTRA_MM
        yield i, phase, k, delta, rate


@dataclass(slots=True)
class Tape:
    """Sparse geometry history and /2 emissions with identical interval indexing."""

    trial: Trial
    cells: np.ndarray
    ends: np.ndarray
    unsealed: np.ndarray

    def solid(self, tick, *, fluid=False):
        if not 0 <= tick <= self.ends.size:
            raise ValueError("Tick outside mechanical trial")
        g = self.trial.world.grid
        stock = g.solid.copy()
        if tick:
            stock.flat[self.cells[: self.ends[tick - 1]]] = False
        if fluid:
            # Prevent a sub-voxel film from turning into an early fluid path.
            # The terminal layer stays closed until the column is actually open.
            bottom = int(np.flatnonzero(g.solid.any((0, 1)))[0])
            stock[:, :, bottom] |= self.unsealed > tick
        return stock


def record(case=Experiment(), *, h=1 / 3, dt=DT, capture=True):
    ends = []
    opened = None

    def consume(world, row):
        nonlocal opened
        g = world.grid
        if opened is None:
            opened = world.columns.astype(np.int32) * np.iinfo(np.int32).max
        ends.append(len(g.removed))
        if world.through is not None and row.sample.cut.removed_mm3 > 0:
            residual = np.sum(g.solid * (1 - g.wear), axis=2) * g.h
            opened[(opened > g.index) & (residual < 1.0e-8)] = g.index

    r = run_path(case, route(case), h=h, dt=dt, capture=capture, consume=consume)
    if r.summary["emissions"] != PHASE_INTERFACE or len(r.samples) != len(ends):
        raise RuntimeError("Incompatible emission history")
    return Tape(
        r, np.array(r.world.grid.removed, np.int32), np.array(ends, np.int32), opened
    )
