"""Synthetic wet lamina task. Reuse accepted M1 /2 intervals without changing M1."""

from dataclasses import dataclass

import numpy as np

from .cut import PHASE_INTERFACE
from .lamina import Experiment
from .sweep import Action, DT, Trial, path, run_path


PROJECTED = "atlas-l4-saline/2"
ENGINE = "atlas-l4-saline/3"
SUSPENSION = "atlas-l4-saline/4"
REFLECTED = "atlas-l4-saline/5"
MIXED = "atlas-l4-saline/6"
TASK = "l4-lavage/1"
WASH_TASK = "l4-lavage/2"
ACCESS_TASK = "l4-lavage/3"
# Synthetic clearance manoeuvre after the vertical exit. Keep the
# combined robot speed within the same 7 mm/s mechanical limit.
SHIFT_S = 1.25
PARK_S = 1.80
DIAGONAL_MM_S = 4.8
SIDE_MM_S = 6.9
WASH_S = 4.0
LIFT_S = 1.6
LIFT_MM_S = 5.0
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
    wash_tick: int | None = None
    withdraw: bool | None = None
    access: bool = False

    @property
    def task(self):
        if self.access:
            return ACCESS_TASK
        return TASK if self.wash_tick is None else WASH_TASK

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
    """Original wet cutting tape ending at the drive hold, for /1 comparisons."""
    return _record(case, h, dt, capture, None)


def wash(case=Experiment(), *, withdraw=True, h=1 / 3, dt=DT, capture=True):
    """/2 starts both post-stop arms from the same driven cut. Time is paired."""
    if type(withdraw) is not bool:
        raise ValueError("Choose withdraw or hold")
    return _record(case, h, dt, capture, withdraw)


def irrigate(case=Experiment(), *, withdraw=True, h=1 / 3, dt=DT, capture=True):
    """The /3 task moves the unpowered shaft aside to allow physical tube access."""
    if type(withdraw) is not bool:
        raise ValueError("Choose withdraw or hold")
    return _record(case, h, dt, capture, withdraw, access=True)


class Openings:
    """Removed cells and freed columns after every accepted interval."""

    def __init__(self, world):
        self.ends = []
        self.unsealed = world.columns.astype(np.int32) * np.iinfo(np.int32).max

    def add(self, world, row):
        g = world.grid
        self.ends.append(len(g.removed))
        if world.through is not None and row.sample.cut.removed_mm3 > 0:
            residual = np.sum(g.solid * (1 - g.wear), axis=2) * g.h
            self.unsealed[(self.unsealed > g.index) & (residual < 1.0e-8)] = g.index


def leave(dt, *, withdraw=True, access=True):
    """Lift the stopped tool. For tube access move its shaft aside as well."""
    for j in range(round(WASH_S / dt)):
        up = withdraw and j < round(LIFT_S / dt)
        v = LIFT_MM_S if up else 0.0
        shift = access and withdraw and round(SHIFT_S / dt) <= j < round(PARK_S / dt)
        if shift:
            vy = -DIAGONAL_MM_S if up else -SIDE_MM_S
            yield "park", Action((0.0, vy, v), 0.0)
        else:
            yield "withdraw" if up else "wash", Action((0.0, 0.0, v), 0.0)


def _record(case, h, dt, capture, withdraw, *, access=False):
    history = None

    def consume(world, row):
        nonlocal history
        if history is None:
            history = Openings(world)
        history.add(world, row)

    start = None

    def tail():
        nonlocal start
        if withdraw is None:
            return
        start = len(history.ends)
        yield from leave(dt, withdraw=withdraw, access=access)

    r = run_path(
        case,
        route(case),
        h=h,
        dt=dt,
        capture=capture,
        consume=consume,
        after_stop=tail(),
    )
    if r.summary["emissions"] != PHASE_INTERFACE or len(r.samples) != len(history.ends):
        raise RuntimeError("Incompatible emission history")
    return Tape(
        r,
        np.array(r.world.grid.removed, np.int32),
        np.array(history.ends, np.int32),
        history.unsealed,
        start,
        withdraw,
        access,
    )
