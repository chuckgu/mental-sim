"""Implicit translational compliance for the offline M1 fixture.

Forces in N on the translating tool, distances in mm, spindle torque in N m.
The prescribed-position ablation in milling.CuttingGrid.advance is never used
by this driver. Trials have no effect on the cutting grid or material ledger.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import root

from .actuation import fixture_inertia
from .cut import Layer, MARROW, NO_MARROW, PhaseStep, EMPTY, ZERO
from .fragments import chip_um
from .milling import MAX_RPM, _scaled, _length
from .plate import breakthrough


@dataclass(frozen=True, slots=True)
class Support:
    # Artificial inertia is an optional 3x3 matrix for analytic tests.
    lambda_kg: tuple | None = None
    response_s: float = 0.010
    hard_n_mm: float = 3200.0
    yield_mpa: float = 1.92
    alarm_n: float = 3.0
    rotor_s: float = 0.055
    mu: float = 0.30

    def __post_init__(self):
        if self.lambda_kg is not None:
            a = np.asarray(self.lambda_kg, dtype=float)
            if (
                a.shape != (3, 3)
                or not np.isfinite(a).all()
                or not np.allclose(a, a.T)
                or np.linalg.eigvalsh(a)[0] <= 0
            ):
                raise ValueError("Invalid task-space inertia")
        if not 0.0 <= self.mu <= 2.0 or any(
            type(x) not in (int, float) or not 0 < x < math.inf
            for x in (
                self.hard_n_mm,
                self.response_s,
                self.yield_mpa,
                self.alarm_n,
                self.rotor_s,
            )
        ):
            raise ValueError("Invalid support")


@dataclass(slots=True)
class Sample:
    cut: PhaseStep
    target_mm: np.ndarray
    tip_mm: np.ndarray
    force_n: np.ndarray
    support_n: np.ndarray
    spring_n: np.ndarray
    overlap_mm: float
    balance_n: float
    utilization: float
    demand_nm: float
    drag_nm: float
    drag_heat_j: float
    next_rpm: float
    alarm: bool
    stalled: bool
    pore_release: np.ndarray
    crush_j: float
    stored_j: float
    work_residual_j: float
    max_local_bite_um: float

    @property
    def lag_mm(self):
        return self.target_mm - self.tip_mm

    @property
    def load_n(self):
        return math.hypot(*self.force_n)


def _vec(position):
    p = np.asarray(position, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Invalid 3D vector")
    return p.copy()


def _near(grid, p, pad):
    reach = (grid.mill.radius + grid.h * 0.5) * max(1.0, grid.mill.aspect) + pad
    lo = np.maximum(0, np.floor((p - reach - grid.lo) / grid.h).astype(int))
    hi = np.minimum(grid.shape, np.ceil((p + reach - grid.lo) / grid.h).astype(int) + 1)
    if np.any(lo >= hi):
        return None
    sl = tuple(map(slice, lo, hi))
    delta = grid.xyz[sl] - p
    wear = grid.wear[sl]
    mask = (
        grid.solid[sl]
        & (wear < 1)
        & (np.einsum("...i,...i->...", delta, delta) <= reach**2)
    )
    if not mask.any():
        return None
    return tuple(i + j for i, j in zip(lo, np.nonzero(mask)))


def overlap_mm(grid, tip, axis):
    """Re-query the surviving surface, independent of the last trial."""
    ix = _near(grid, np.asarray(tip), 0.0)
    if ix is None:
        return 0.0
    _, distance = _scaled(
        grid.xyz[ix] - tip, np.asarray(axis), 1 / grid.mill.aspect**2 - 1
    )
    return max(
        0.0, float(np.max(grid.mill.radius + grid.h * (0.5 - grid.wear[ix]) - distance))
    )


@dataclass(slots=True)
class Contact:
    force: np.ndarray
    support: np.ndarray
    ix: tuple
    delta: np.ndarray
    take: np.ndarray
    crush: np.ndarray
    blocked: np.ndarray
    traction: np.ndarray
    edge_um: np.ndarray
    impact_um: np.ndarray
    ft: np.ndarray
    normal_n: float
    torque: float
    demand: float
    usage: float
    drag: float


def affordable(done, torque, limit):
    """The part of the reach at which all cells together need the `limit`.

    What a cell needs grows in proportion until it is `done`, and then stays."""
    order = np.argsort(done[torque > 0.0])
    done, torque = (x[torque > 0.0][order] for x in (done, torque))
    growth = np.cumsum((torque / done)[::-1])[::-1]
    need = np.cumsum(torque) - torque + done * growth
    k = np.searchsorted(need, limit)
    return float(done[k] - (need[k] - limit) / growth[k])


class Patch:
    """Local shape data reused across nonlinear solves within an interval."""

    def __init__(self, grid, tip, axis, support, dt, rpm, pad):
        self.grid, self.tip, self.axis, self.support = grid, tip, axis, support
        self.dt, self.rpm, self.pad = dt, rpm, pad
        m, h = grid.mill, grid.h
        self.omega = math.tau * rpm / 60
        self.limit = m.torque_limit(rpm)
        self.inv = 1 / m.aspect**2 - 1
        # Per-area Winkler foundation. Its nominal secant under a ball
        # follows integral(gap dA) ~ pi R depth^2 at a depth of 0.1 mm.
        self.stiff = support.hard_n_mm * h * h / (math.pi * m.radius * 0.1)
        ix = _near(grid, tip, pad)
        self.ix = ix
        if ix is None:
            return
        self.delta = grid.xyz[ix] - tip
        self.old = grid.wear[ix]
        self.rest = m.radius + h * (0.5 - self.old)
        prior = _scaled(self.delta, self.axis, self.inv)[1]
        self.backlog = np.maximum(0.0, self.rest - prior)
        # A stopped burr crushes the net as a whole, so the share of pores that
        # it can close is that of the layer.
        self.phi = grid.fractions[grid.layers[ix]] / (1 - grid.compacted[ix])
        self.price = grid.work(ix) / (1 - grid.compacted[ix])
        self.soft = grid.layers[ix] == Layer.TRABECULAR

    def resolve(self, dx, *, full=False):
        if self.ix is None:
            return None if full else 0.0
        g, dt = self.grid, self.dt
        h, m = g.h, g.mill
        d = self.delta - dx
        grad, r = _scaled(d, self.axis, self.inv)
        gap = self.rest - r
        on = gap > 1.0e-13
        if not on.any():
            return None if full else 0.0
        delta = d[on]
        grad = grad[on]
        potential = gap[on]
        room = 1 - self.old[on]
        normal = -grad / np.maximum(_length(grad), 1.0e-15)[:, None]
        z = np.zeros_like(potential)
        take = ft = edge = impact = crush = z
        force = np.zeros(3)
        traction = None
        usage = demand = torque = normal_n = 0.0
        if self.rpm:
            v = dx / dt
            tangent = np.cross(self.axis, delta)
            lever = np.maximum(_length(tangent), h / math.sqrt(6.0))
            tangent /= lever[:, None]
            surface = self.omega * lever * 0.001
            approach = -(normal @ v)
            edges = m.flutes(lever)
            # Stock outside the last swept surface includes any backlog.
            # A rotating edge consumes that stock in the current interval,
            # subject to available work. No residence-time penalty here.
            edge_speed = np.maximum(
                np.maximum(0.0, approach),
                self.backlog[on] * (self.rpm * edges / 60.0),
            )
            edge = edge_speed * (60000.0 / (self.rpm * edges))
            u, ratio, shear = g.law.fields(edge, surface)
            price = self.price[on]
            u *= price
            shear *= price
            extension = np.clip(
                (edge - 150.0) * 0.001, 0.0, m.population.law.spacing_mm
            )
            available = np.minimum(room, (potential + extension) / h)
            available[surface + (tangent @ v + ratio * approach) * 0.001 <= 0.0] = 0.0
            q = available * (h**3 / dt)
            area = np.minimum(
                h * h, q / np.maximum(edge_speed, 0.001 * self.rpm * edges / 60000.0)
            )
            ft = u * q / surface + shear * area
            demand = float(lever @ ft) * 0.001
            usage = demand / self.limit
            take = available
            if usage > 1.0:
                # A partial edge sweep can still finish a thin cell.
                # Allocate a common fraction of the requested radial reach,
                # not a fraction of every remaining cell. Reallocate unused
                # torque from cells completed before the end of that reach.
                reach = (potential + extension) / h
                cost = np.divide(
                    ft, available, out=np.zeros_like(ft), where=available > 0.0
                )
                slope = lever * cost * 0.001
                duty = 1.0 / usage
                while True:
                    take = np.minimum(available, reach * duty)
                    unfinished = take < available
                    excess = float(slope @ take) - self.limit
                    if excess <= 1.0e-14:
                        break
                    rate = float(slope[unfinished] @ reach[unfinished])
                    if rate == 0.0:
                        # Every cell would be finished within this reach.
                        duty = affordable(available / reach, slope * take, self.limit)
                        take = np.minimum(available, reach * duty)
                        break
                    duty -= excess / rate
                ft = cost * take
            torque = float(lever @ ft) * 0.001
            traction = (normal * ratio[:, None] - tangent) * ft[:, None]
            force = traction.sum(0)
            normal_n = float(ft @ ratio)
            impact = self.backlog[on] * 1000.0
        elif self.soft[on].any():
            # Return mapping to a pressure plateau up to local densification.
            yield_mm = self.support.yield_mpa * h * h / self.stiff
            pores = room * np.maximum(0.0, 1.0 - self.phi[on])
            crush = np.where(
                self.soft[on], np.clip((potential - yield_mm) / h, 0.0, pores), 0.0
            )
        blocked = np.where(
            room <= take + crush, 0.0, np.maximum(0.0, potential - h * (take + crush))
        )
        # The support integral terminates at the back face of a
        # partially cut cell. A vanishing sliver must carry vanishing load.
        engaged = np.minimum(blocked, h * np.maximum(0.0, room - take - crush))
        support = (engaged @ normal) * self.stiff
        drag = (
            float(engaged @ lever) * self.stiff * self.support.mu * 0.001
            if self.rpm and usage > 1.0
            else 0.0
        )
        if not full:
            return force + support
        return Contact(
            force,
            support,
            tuple(q[on] for q in self.ix),
            delta,
            take,
            crush,
            blocked,
            traction,
            edge,
            impact,
            ft,
            normal_n,
            torque,
            demand,
            usage,
            drag,
        )

    def commit(self, dx, contact):
        g, m = self.grid, self.grid.mill
        p = self.tip + dx
        v = dx / self.dt
        args = dict(
            time_s=g.elapsed + self.dt,
            dt_s=self.dt,
            axis=tuple(self.axis),
            velocity_mm_s=tuple(v),
            rpm=self.rpm,
            chip_um=chip_um(math.hypot(*v), self.rpm, m.edges),
        )
        c = contact
        g.utilization = 0.0 if c is None else c.usage
        g.demand_nm = 0.0 if c is None else c.demand
        g.demand_w = self.omega * g.demand_nm
        g.saturated += int(g.utilization > 1.0)
        if c is None or not c.take.any():
            return g._account(PhaseStep(**args, parcels=EMPTY))
        split = None
        if m.plate:
            split = breakthrough(
                g, c.ix, c.take, c.delta, np.maximum(0.0, c.traction[:, 2])
            )
        moment = np.cross(c.delta, c.traction).sum(0) * 0.001
        moment -= self.axis * (c.torque + float(moment @ self.axis))
        work = self.dt * (c.torque * self.omega - 0.001 * float(c.force @ v))
        return g._account(
            g._finish(
                args,
                c.ix,
                c.take,
                c.edge_um,
                c.impact_um,
                split,
                p,
                self.axis,
                v,
                self.omega,
                c.force,
                moment,
                c.normal_n,
                float(c.ft.sum()),
                c.torque,
                work,
            )
        )


class BalanceFailure(RuntimeError):
    """A failed contact trial. The tissue and plant have not advanced."""


class Drive:
    """Unclipped spring, inertia and damper with implicit material reactions."""

    def __init__(
        self, grid, tip, *, axis=(0.0, 0.0, 1.0), support=Support(), robot=None
    ):
        self.tip = _vec(tip)
        self.axis = _vec(axis)
        if abs(float(self.axis @ self.axis) - 1.0) > 1.0e-9:
            raise ValueError("Spindle axis must be normalized")
        if overlap_mm(grid, self.tip, self.axis) > 1.0e-8:
            raise ValueError("Initial pose intersects uncut stock")
        self.velocity = np.zeros(3)
        self.target = self.tip.copy()
        self.support = support
        self.robot = robot
        if robot is not None and (
            support.lambda_kg is not None
            or np.linalg.norm(robot.position - self.tip) > 1.0e-6
        ):
            raise ValueError("Initial robot and stock coordinates disagree")
        self._set_inertia(
            fixture_inertia()
            if support.lambda_kg is None
            else np.array(support.lambda_kg)
        )
        self.grid = grid
        self.set_rpm = self.rpm = grid.mill.rpm
        self.stalled = False
        self.compacted_mm3 = self.crush_j = 0.0
        self.last = None
        self.releases = []
        self.total_residual_j = 0.0
        self.stored_j = 0.0
        self.contact_work_j = 0.0
        self.previous_force = np.zeros(3)

    def _set_inertia(self, inertia):
        self.mass = inertia * 0.001
        self.k = self.mass / self.support.response_s**2
        self.damping = self.mass * (2.0 / self.support.response_s)

    def _solve(self, dt, free, keff, external, working_rpm):
        pad = max(0.1, math.hypot(*free) * 1.5)
        guess = self.velocity * dt
        # Rebuild the local support if a trial moves beyond the crop.
        for _ in range(4):
            patch = Patch(
                self.grid, self.tip, self.axis, self.support, dt, working_rpm, pad
            )
            if patch.ix is None and self.robot is None:
                return patch, free, None, 0.0

            def residual(dx):
                applied = patch.resolve(dx)
                if self.robot is not None:
                    return self.robot.residual(dx, external + applied)
                return keff @ (dx - free) - applied

            if not np.any(residual(free)):
                return patch, free, patch.resolve(free, full=True), 0.0

            def jac(x):
                # Absolute differences resolve small symmetric components
                # of the six-joint plant as well as near-tangent contacts.
                eps = 2.0e-8
                fx = residual(x)
                return np.array(
                    [(residual(x + e) - fx) / eps for e in np.eye(3) * eps]
                ).T

            err = math.inf
            for initial in (guess, free, np.zeros(3), 0.5 * guess, -guess, 2 * guess):
                result = root(
                    residual,
                    initial,
                    jac=jac,
                    options={"xtol": 1.0e-9, "diag": np.ones(3)},
                )
                value = math.hypot(*result.fun)
                if value < err:
                    dx, err = result.x, value
                if err < 1.0e-7:
                    break
            if err >= 1.0e-6:
                # At a transition to a different set of loaded cells the
                # usual finite difference scale may straddle the contact.
                retry = root(residual, free, options={"xtol": 1.0e-10})
                if math.hypot(*retry.fun) < err:
                    dx, err = retry.x, math.hypot(*retry.fun)
            if err >= 1.0e-6:
                # During a transition between sliding and rest the root
                # may be closer to the static balance than to the incoming
                # velocity. Use that equilibrium only as a starting guess.
                rest = Patch(self.grid, self.tip, self.axis, self.support, dt, 0.0, pad)

                def blocked(x):
                    f = rest.resolve(x)
                    if self.robot is not None:
                        return self.robot.residual(x, external + f)
                    return keff @ (x - free) - f

                stop = root(blocked, guess).x
                for seed in (
                    stop,
                    0.1 * free,
                    0.25 * free,
                    0.1 * guess,
                    0.5 * free,
                    0.5 * (dx + stop),
                    dx,
                ):
                    result = root(
                        residual, seed, options={"xtol": 1.0e-10, "eps": 1.0e-19}
                    )
                    val = math.hypot(*result.fun)
                    if val < err:
                        dx, err = result.x, val
                    if err < 1.0e-7:
                        break
            if not err < 1.0e-6:
                raise BalanceFailure(
                    f"Implicit force balance failed at {self.grid.elapsed:.6f} s: {err:.6g} N"
                )
            if math.hypot(*dx) <= pad:
                return patch, dx, patch.resolve(dx, full=True), err
            pad = math.hypot(*dx) * 1.25
        raise RuntimeError("Unable to bound moving contact")

    def _rotor(self, dt, drag):
        # Material flux divided by dt is not an estimate of the rotor's
        # decelerating torque. Only the remaining contact can brake the rotor.
        old = self.rpm
        if old > 0.0 and drag > 0.0:
            limit = self.grid.mill.torque_limit(old)
            decel = self.set_rpm * drag / (self.support.rotor_s * limit)
            self.rpm = max(0.0, old - dt * decel)
            if self.rpm < 1.0:
                self.rpm = 0.0
                self.stalled = True
            # The excess drag spends angular kinetic energy. It is separate
            # from the budget of the controlled spindle applied to the cut.
            duration = (old - self.rpm) / decel
            return drag * 0.5 * (old + self.rpm) * (math.tau / 60) * duration
        if not self.stalled and self.grid.utilization < 1.0:
            headroom = 1.0 - self.grid.utilization
            self.rpm += (self.set_rpm - self.rpm) * (
                -math.expm1(-dt * headroom / self.support.rotor_s)
            )
        return 0.0

    def _release(self, cut, command, fractured):
        if fractured:
            direction = self.target - self.tip
            length = math.hypot(*direction)
            vector = direction / length if length > 1.0e-10 else -self.axis
            self.releases.append(
                dict(
                    through_s=cut.time_s,
                    tip_mm=self.tip.tolist(),
                    command_mm=command.tolist(),
                    direction=vector.tolist(),
                    break_lag_mm=length,
                    jump_mm=0.0,
                    jump_time_s=cut.time_s,
                    travel_mm=0.0,
                )
            )
        for entry in reversed(self.releases):
            if cut.time_s - entry["through_s"] > 0.100000001:
                break
            travel = float((self.tip - entry["tip_mm"]) @ entry["direction"])
            extra = travel - float((command - entry["command_mm"]) @ entry["direction"])
            if extra > entry["jump_mm"]:
                entry.update(jump_mm=extra, travel_mm=travel, jump_time_s=cut.time_s)

    def step(self, target_mm, dt, *, rpm=None, external_n=ZERO):
        target = _vec(target_mm)
        external = _vec(external_n)
        if not 0 < dt <= 0.02 or (rpm is not None and not 0 <= rpm <= MAX_RPM):
            raise ValueError("Invalid time step or spindle request")
        if rpm is not None:
            if rpm == 0:
                self.stalled = False
                self.rpm = 0.0
            self.set_rpm = float(rpm)
        # Backward Euler, including the (potentially much stiffer)
        # unremoved stock. The unknown is the realised tip increment.
        if self.robot is not None:
            self.velocity = self.robot.prepare(target, dt, self.support.response_s)
            self._set_inertia(self.robot.inertia)
        keff = self.k + self.damping / dt + self.mass / dt**2
        free = np.linalg.solve(
            keff,
            self.k @ (target - self.tip) + self.mass @ self.velocity / dt + external,
        )
        before = self.last.drag_nm if self.last is not None and self.rpm else 0.0
        # Predict the half-step speed using the last physical load. When
        # friction would exhaust the shaft momentum in this interval, the
        # stopped contact is solved first, with no sub-step cutting credit.
        predicted = self.rpm - dt * self.set_rpm * before / (
            self.support.rotor_s * self.grid.mill.torque_limit(self.rpm)
        )
        working_rpm = 0.5 * (self.rpm + predicted) if predicted > 0.0 else 0.0
        patch, dx, c, err = self._solve(dt, free, keff, external, working_rpm)
        breaks = len(self.grid.breaks)
        cut = patch.commit(dx, c)
        drag = 0.0 if c is None else c.drag
        drag_heat = self._rotor(
            dt, before if predicted < 0.0 else 0.5 * (before + drag)
        )
        pore = NO_MARROW
        plastic = 0.0
        if c is not None and c.crush.any():
            j = c.crush > 0.0
            ix = tuple(i[j] for i in c.ix)
            amount = c.crush[j]
            pore = np.empty(len(amount), dtype=MARROW)
            pore["layer"] = self.grid.layers[ix]
            pore["position_mm"] = self.grid.xyz[ix]
            pore["volume_mm3"] = amount * self.grid.h**3
            pore.flags.writeable = False
            self.grid._apply(ix, amount, crushing=True)
            bulk = float(pore["volume_mm3"].sum())
            self.compacted_mm3 += bulk
            plastic = bulk * self.support.yield_mpa * 0.001
            self.crush_j += plastic
        support = np.zeros(3) if c is None else c.support
        max_gap = 0.0 if c is None else float(c.blocked.max())
        force = np.asarray(cut.force_n) + support
        speed = dx / dt
        lag = target - self.tip - dx
        spring = self.k @ lag
        # Command work and external work account for the servo. The support
        # work stays out of the thermal partition of the rotating edge.
        delta_target = target - self.target
        energy = 0.0005 * float(lag @ self.k @ lag + speed @ self.mass @ speed)
        d_lag = delta_target - dx
        d_speed = speed - self.velocity
        losses = 0.0005 * float(
            d_lag @ self.k @ d_lag + d_speed @ self.mass @ d_speed
        ) + 0.001 * dt * float(speed @ self.damping @ speed)
        contact = -0.001 * float(support @ dx)
        residual = (
            0.001 * float(spring @ delta_target + external @ dx)
            - energy
            + self.stored_j
            - losses
            - contact
            - cut.feed_j
        )
        self.stored_j = energy
        self.total_residual_j += residual
        self.contact_work_j += contact
        self.tip = (
            self.tip + dx
            if self.robot is None
            else self.robot.advance(dx, force + external)
        )
        self.target = target
        self.velocity = speed
        self.previous_force = force
        self._release(cut, target, len(self.grid.breaks) > breaks)
        self.last = Sample(
            cut,
            target.copy(),
            self.tip.copy(),
            force,
            support,
            spring,
            max_gap,
            err,
            self.grid.utilization,
            self.grid.demand_nm,
            drag,
            drag_heat,
            self.rpm,
            math.hypot(*force) >= self.support.alarm_n,
            self.stalled,
            pore,
            plastic,
            energy,
            residual,
            float(c.edge_um[c.take > 0].max())
            if c is not None and c.take.any()
            else 0.0,
        )
        return self.last
