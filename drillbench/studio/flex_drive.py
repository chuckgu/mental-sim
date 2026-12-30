"""Joint implicit step of the existing milling servo and a deformable window."""

from dataclasses import dataclass, replace
import math
import numpy as np

from .cannula import PORTAL
from .contact_field import Tool
from .lamina import TOP
from .servo import Drive, BalanceFailure


@dataclass(frozen=True, slots=True)
class Response:
    time_s: float
    dt_s: float
    rpm: float
    burr_n: tuple
    lip_n: tuple
    lift_n: float
    balance_n: float
    tissue_balance_n: float
    work_error_n_mm: float
    external_n_mm: float
    overlap_mm: float
    peak_mm: float
    min_j: float
    iterations: int
    burr_mm2: float
    lip_mm2: float


def attach(world, body):
    d = world.drive
    if d.last is not None or d.grid.elapsed or isinstance(d, CompliantDrive):
        raise ValueError("Attach tissue only at the initial pose")
    next_drive = CompliantDrive(
        d.grid, d.tip, body=body, axis=d.axis, robot=d.robot, support=d.support
    )
    next_drive.rpm, next_drive.set_rpm = d.rpm, d.set_rpm
    world.drive = next_drive
    return next_drive


class CompliantDrive(Drive):
    def __init__(self, grid, tip, *, body, **settings):
        super().__init__(grid, tip, **settings)
        self.body = body
        self.responses = []
        self.mouth_at = lambda t, dt, a, b: PORTAL
        self.applied = None
        self.record = None
        self._trial = None
        self._burr = np.zeros(3)
        self._top = float(body.rest[body.skin.nodes, 2].max())

    def _solve(self, dt, free, keff, external, working_rpm):
        # Drive.step prepares the joint model once. Neither solving for
        # a trial tip nor querying the tissue advances the arm or stock.
        body = self.body
        start = self.tip - TOP
        reaction = self._burr
        initial = None
        for _ in range(8):
            patch, dx, c, err = super()._solve(
                dt,
                free + np.linalg.solve(keff, reaction),
                keff,
                external + reaction,
                working_rpm,
            )
            ball = Tool.ball(start + dx)
            tube = Tool.tube(self.mouth_at(self.grid.elapsed, dt, start, ball.point))
            if (
                not body.tools
                and self.applied is None
                and min(ball.bottom, tube.bottom) >= self._top
            ):
                return patch, dx, c, err
            try:
                trial = body.solve(
                    (ball, tube), dt=dt, applied_n=self.applied, initial=initial
                )
            except ArithmeticError as exc:
                raise BalanceFailure("Unresolved tissue step") from exc
            force = trial.loads[0].force_n
            left = math.hypot(*(force - reaction))
            if left < 1.0e-8 and err + left < 1.0e-6:
                # This is the private 3-vector copied at the start of
                # Drive.step. Account for tissue work as external work in
                # the servo ledger. No tissue work enters bone heat or wear.
                external += force
                self._trial = trial
                return patch, dx, c, err + left
            reaction = force
            initial = trial.x
        raise BalanceFailure("Unresolved arm and tissue balance")

    def step(self, target_mm, dt, **settings):
        self._trial = None
        sample = super().step(target_mm, dt, **settings)
        t = self._trial
        if self.record is not None:
            self.record(self.grid.elapsed, t)
        if t is None:
            return sample
        body = self.body
        body.accept(t)
        burr, lip = t.loads
        self._burr = burr.force_n
        total = sample.force_n + self._burr
        self.previous_force = total
        self.last = replace(
            sample, force_n=total, alarm=math.hypot(*total) >= self.support.alarm_n
        )
        self.responses.append(
            Response(
                self.grid.elapsed,
                dt,
                sample.cut.rpm,
                tuple(map(float, self._burr)),
                tuple(map(float, lip.force_n)),
                float(self.applied[:, 2].sum()) if self.applied is not None else 0.0,
                sample.balance_n,
                t.residual_n,
                t.error_n_mm,
                t.external_n_mm,
                max(burr.overlap_mm, lip.overlap_mm),
                float(np.linalg.norm(t.x - body.rest, axis=1).max()),
                t.min_j,
                t.iterations,
                burr.area_mm2,
                lip.area_mm2,
            )
        )
        # Once the unloaded body has relaxed to roundoff, avoid solving a
        # stationary volume at every remaining arm sample.
        if (
            self.applied is None
            and min(tool.bottom for tool in t.tools) > self._top
            and t.total_n_mm < 1e-18
            and np.max(abs(t.x - body.rest)) < 1e-8
            and not any(c.area_mm2 for c in t.loads)
        ):
            body.tools = ()
        return self.last
