"""Local M1 milling in a mutable fractional solid, all lengths in mm.

The coupon extension, motor characteristic and layer assignments are
research hypotheses. Nothing here specifies an operating value for a
physical robot or a patient.
"""

from dataclasses import dataclass
import math

import numpy as np

from .contact_law import frozen
from .fluted import fitted, spaced, FLUTED, SPACED, MAX_BITE_UM
from .cut import Layer, Mechanism, PhaseStep, PARCEL, MARROW, EMPTY, kinetic_j
from .fragments import chip_um, COARSE_MM
from .material import Composition, REFERENCE_CORTEX
from .plate import breakthrough
from .population import Population
from .thermal import GC, SLIP, partition

# NOUVAG Electronic Motor 21, REF 2098nou. Only the two separate maxima
# are specified. A torque region followed by a constant-power region
# and the three shaft budgets are assumptions, not motor ratings.
MAX_RPM = 80000.0
STALL_NM = 0.03
POWER_BUDGETS = (60.0, 90.0, 120.0)
SUSTAINED_W = POWER_BUDGETS[1]


@dataclass(frozen=True, slots=True)
class Mill:
    law: str = "size:bite"
    diameter: float = 3.3
    aspect: float = 1.0
    rpm: float = 40000.0
    edges: int = 4
    turns: float = 5.0
    resistance: float = 1.0
    stall_nm: float = STALL_NM
    max_power_w: float = SUSTAINED_W
    strength_mpa: float = 134.0
    plate: bool = True
    ejection_fraction: float = SLIP
    population: Population = Population()
    composition: Composition = Composition()
    burr: str = "diamond"
    normal_ratio: float | None = None

    def __post_init__(self):
        params = (
            self.diameter,
            self.aspect,
            self.turns,
            self.resistance,
            self.stall_nm,
            self.max_power_w,
            self.strength_mpa,
        )
        if (
            any(
                type(p) not in (int, float) or not math.isfinite(p) or p <= 0
                for p in params
            )
            or self.max_power_w > max(POWER_BUDGETS)
            or self.stall_nm > STALL_NM
            or not 0 <= self.ejection_fraction <= 1
            or not isinstance(self.composition, Composition)
            or type(self.plate) is not bool
            or not isinstance(self.population, Population)
            or type(self.rpm) not in (int, float)
            or not 0 <= self.rpm <= MAX_RPM
            or type(self.edges) is not int
            or not 1 <= self.edges <= 64
        ):
            raise ValueError("Invalid mill")
        # Resolve now so a mismatched family cannot reach the solver.
        _ = self.coefficients

    @classmethod
    def for_stage(cls, stage):
        if stage == "bulk":
            return cls(
                burr="fluted", law=FLUTED, normal_ratio=1.0, edges=8, rpm=80000.0
            )
        if stage == "finish":
            return cls()
        raise ValueError("Unknown offline milling stage")

    @property
    def coefficients(self):
        if (
            self.burr == "fluted"
            and self.law in (FLUTED, SPACED)
            and type(self.normal_ratio) in (float, int)
        ):
            return fitted(self.normal_ratio, self.edges, self.law)
        if (
            self.burr == "diamond"
            and self.normal_ratio is None
            and isinstance(self.law, str)
        ):
            return frozen(self.law)
        raise ValueError("Tool and force law do not match")

    def flutes(self, lever):
        """Edges that pass a point this far from the shaft axis, in mm."""
        if self.law != SPACED:
            return self.edges
        return spaced(self.edges, lever / self.radius)

    @property
    def tool_id(self):
        return f"ball-{self.burr}/1"

    def observe(self):
        """Public mounting state. The coefficient set stays internal."""
        return dict(
            tool_id=self.tool_id,
            burr=self.burr,
            diameter_mm=self.diameter,
            aspect=self.aspect,
        )

    def outside(self, rpm, feed, max_bite_um, *, angle=None, depth=None):
        """Geometric warnings for reports, never a claim of tissue validity."""
        if self.burr == "fluted":
            diameter = 5.0
            speeds = (80000.0, 80000.0)
            feeds = (1.0, 8.0)
            depths = (0.62, 1.64)
            reference_angle = 20.0
        else:
            diameter = 4.0
            speeds = (20000.0, 60000.0)
            feeds = (1 / 3, 1.0)
            depths = (0.2, 0.4)
            reference_angle = 0.0
        checks = dict(
            diameter=self.diameter != diameter,
            aspect=self.aspect != 1.0,
            rpm=not speeds[0] <= rpm <= speeds[1],
            feed=not feeds[0] <= feed <= feeds[1],
            angle=angle is not None and abs(angle - reference_angle) > 1.0e-6,
            depth=depth is not None and not depths[0] <= depth <= depths[1],
            local_bite=self.burr == "fluted" and max_bite_um > MAX_BITE_UM,
        )
        return tuple(k for k, v in checks.items() if v)

    @property
    def radius(self):
        return self.diameter / 2

    def torque_limit(self, rpm):
        cap = self.stall_nm
        return min(cap, self.max_power_w * 60 / (math.tau * rpm)) if rpm > 0 else cap


def _length(v):
    return np.sqrt(np.einsum("ij,ij->i", v, v))


def _scaled(delta, axis, inv):
    z = delta @ axis
    grad = delta + (inv * z)[:, None] * axis if inv else delta
    rho = np.sqrt(np.maximum(np.einsum("ij,ij->i", grad, delta), 0))
    return grad, rho


def _elastic(d0, d1, r0, r1, limit, k):
    """Discrete potential gradient. k includes the cell volume in N/mm."""
    a = np.maximum(0.0, limit - r0)
    b = np.maximum(0.0, limit - r1)
    active = (a > 0) & (b > 0)
    fraction = np.divide(
        b - a, r0 - r1, out=np.zeros_like(a), where=(r0 != r1) & ~active
    )
    fraction[active] = 1.0
    # (rho0-rho1) = (d0+d1).(p1-p0)/(rho0+rho1) for q-p distances.
    scale = 0.5 * k * (a + b) * fraction / np.maximum(r0 + r1, 1e-15)
    force = -(d0 + d1) * scale[:, None]
    return force, 0.5 * k * (b * b - a * a) * 1e-3


class CuttingGrid:
    """Own wear and the exact volume ledger. Rendering reads the same field."""

    def __init__(
        self, axes, initial, layers, mill=Mill(), *, xyz=None, mineral=None
    ):
        self.axes = tuple(np.asarray(a, float) for a in axes)
        if len(self.axes) != 3 or any(a.ndim != 1 or len(a) < 2 for a in self.axes):
            raise ValueError("Invalid cutting axes")
        self.shape = tuple(map(len, self.axes))
        self.lo = np.array([a[0] for a in self.axes])
        h = self.h = float(self.axes[0][1] - self.axes[0][0])
        if (
            h <= 0
            or not all(
                np.allclose(np.diff(a), h, atol=1e-12, rtol=1e-12) for a in self.axes
            )
            or initial.shape != self.shape
            or layers.shape != self.shape
            or not np.isin(layers, list(Layer)).all()
            or layers.dtype.kind not in "ui"
            or not np.all((initial >= 0) & (initial <= 1))
        ):
            raise ValueError("Invalid grid or layer")
        self.xyz = (
            xyz
            if xyz is not None
            else np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1)
        )
        self.mill = mill
        self.layers = layers
        self.costs = mill.composition.work_scale * mill.resistance
        self.fractions = mill.composition.mineral
        # With a value for each cell the struts and the marrow between them
        # are cut one by one. Without it each layer is an even mixture.
        self.mineral = None
        if mineral is not None:
            self.mineral = np.array(mineral, dtype=float)
            if self.mineral.shape != self.shape or not np.all(
                (self.mineral >= 0.0) & (self.mineral <= 1.0)
            ):
                raise ValueError("Invalid mineral fraction")
        self.law = mill.coefficients
        self.field = np.array(initial, dtype="f", order="C", copy=True)
        self.solid = initial >= 0.5
        self.wear = np.zeros(self.shape)
        self.compacted = np.zeros(self.shape)
        z = np.arange(self.shape[2])
        self.base = np.maximum.accumulate(np.where(self.solid, 0, z + 1), axis=2)
        self.roof = np.minimum.accumulate(
            np.where(self.solid, len(z), z)[:, :, ::-1], axis=2
        )[:, :, ::-1]
        self.removed = []
        self.hit = self.spill = 0.0
        self.elapsed = self.total_mm3 = self.mineral_mm3 = self.marrow_mm3 = (
            self.coarse_mm3
        ) = 0.0
        self.drive_j = self.feed_j = self.heat_j = self.fracture_j = self.kinetic_j = (
            self.elastic_j
        ) = 0.0
        self.peak_torque_nm = self.peak_rate_mm3_s = self.max_residual_j = (
            self.peak_w
        ) = 0.0
        self.saturated = self.index = 0
        self.demand_nm = self.demand_w = self.utilization = 0.0
        self.layer_mm3 = np.zeros(len(Layer))
        self.mode_mm3 = np.zeros(len(Mechanism))
        self.first_break = None
        self.breaks = []
        self.last_panel = None
        self.last = None
        self.anatomy = None

    @property
    def residual_j(self):
        return (
            self.drive_j
            + self.feed_j
            - self.heat_j
            - self.fracture_j
            - self.kinetic_j
            - self.elastic_j
        )

    def work(self, ix):
        """Cutting work per bulk volume, relative to the cortical coupon."""
        if self.mineral is None:
            return self.costs[self.layers[ix]]
        return self.mineral[ix] * (self.mill.resistance / REFERENCE_CORTEX)

    def advance(self, previous, current, axis, rpm, dt):
        p0, p1, a = (np.asarray(x, float) for x in (previous, current, axis))
        if (
            any(v.shape != (3,) or not np.isfinite(v).all() for v in (p0, p1, a))
            or abs(a @ a - 1) > 1e-9
            or not 0 <= rpm <= MAX_RPM
            or not 0 < dt < math.inf
        ):
            raise ValueError("Invalid motion, speed or interval")
        v = (p1 - p0) / dt
        feed = math.hypot(*v)
        args = dict(
            time_s=self.elapsed + dt,
            dt_s=dt,
            axis=tuple(a),
            velocity_mm_s=tuple(v),
            rpm=rpm,
            chip_um=chip_um(feed, rpm, self.mill.edges),
        )
        self.demand_nm = self.demand_w = self.utilization = 0.0
        step = self._contact(p0, p1, a, v, feed, args)
        return self._account(step)

    def _account(self, step):
        self.elapsed += step.dt_s
        self.index += 1
        self.last = step
        if step.removed_mm3 or step.normal_n:
            self.total_mm3 += step.removed_mm3
            self.drive_j += step.drive_j
            self.feed_j += step.feed_j
            self.heat_j += step.heat_j
            self.fracture_j += step.fracture_j
            self.kinetic_j += step.kinetic_j
            self.elastic_j += step.elastic_delta_j
            self.peak_torque_nm = max(self.peak_torque_nm, step.torque_nm)
            self.peak_w = max(self.peak_w, step.drive_j / step.dt_s)
            self.peak_rate_mm3_s = max(self.peak_rate_mm3_s, step.rate_mm3_s)
            self.max_residual_j = max(self.max_residual_j, abs(step.residual_j))
            if step.removed_mm3:
                self.mineral_mm3 += step.mineral_mm3
                self.marrow_mm3 += step.marrow_mm3
                p = step.parcels
                self.coarse_mm3 += float(
                    p["volume_mm3"][p["diameter_mm"] >= COARSE_MM].sum()
                )
                self.mode_mm3 += np.bincount(
                    p["mode"], weights=p["volume_mm3"], minlength=len(Mechanism)
                )
        return step

    def _apply(self, ix, fraction, *, crushing=False):
        h = self.h
        old = self.wear[ix]
        new = np.minimum(1.0, old + fraction)
        self.wear[ix] = new
        # Keep the exterior CT isosurface until the eroded surface reaches it.
        before = self.field[ix]
        after = np.minimum(before, 1.0 - new).astype("f")
        self.field[ix] = after
        crossed = (before >= 0.5) & (after < 0.5)
        if crossed.any():
            self.removed.extend(
                np.ravel_multi_index(tuple(k[crossed] for k in ix), self.shape).tolist()
            )
        if crushing:
            # Keep (1-wear)*phi/(1-compacted) unchanged under pore collapse.
            self.compacted[ix] += (1 - self.compacted[ix]) * fraction / (1 - old)
            return
        self.layer_mm3 += h**3 * np.bincount(
            self.layers[ix], weights=fraction, minlength=len(Layer)
        )
        if self.anatomy is not None:
            self.hit += float(fraction @ self.anatomy.goal[ix])
            self.spill += float(fraction @ ~self.anatomy.allowed[ix])

    def _emission(self, ix, take, nominal, impact, split, p, a, v, omega):
        """One deterministic weighted sample per layer, regime and size bin.

        Sample real eroded coordinates with their volume weights. Do not
        place a barycentre inside a void when contact patches are disjoint.
        """
        m = self.mill
        grains = []
        marrow = []

        def emit(jx, amount, h, extra, t):
            layer = self.layers[jx]
            key = layer * 4 + np.searchsorted([10.0, 125.0, 150.0], h, side="right")
            for group in np.unique(key[amount > 0]):
                which = np.flatnonzero((key == group) & (amount > 0))
                material = Layer(int(layer[which[0]]))
                weight = amount[which]
                total = float(weight.sum())
                pos = self.xyz[tuple(k[which] for k in jx)]
                volume = total * self.h**3
                phi = self.fractions[material]
                compacted = self.compacted[jx][which]
                bone = marrows = np.cumsum(weight), total
                if self.mineral is not None:
                    # Bone comes off the struts and marrow out of the gaps.
                    phi = self.mineral[jx][which]
                    held = weight * np.minimum(1.0, phi / (1 - compacted))
                    bone, marrows = (
                        (np.cumsum(w), float(w.sum())) for w in (held, weight - held)
                    )
                if self.mineral is not None or compacted.any():
                    phi = min(1.0, float(weight @ (phi / (1 - compacted))) / total)
                spec = m.population.spectrum(
                    material,
                    float(h[which] @ weight) / total,
                    impact_um=float(extra[which] @ weight) / total,
                    plate_mm=t,
                )

                def drawn(source, u):
                    cdf, amount = source
                    return min(len(cdf) - 1, int(np.searchsorted(cdf, amount * u)))

                # A rotating quantile limits fixed-grid bias without an RNG.
                u = (
                    self.index * 0.618033988749895 + int(group) * 0.414213562373095
                ) % 1.0
                if phi < 1.0:
                    j = drawn(marrows, u)
                    marrow.append((pos[j], volume * (1.0 - phi), material))
                if phi == 0.0:
                    continue
                for item in spec.bins:
                    q = pos[drawn(bone, u)]
                    offset = q - p
                    vel = v + omega * m.ejection_fraction * np.cross(a, offset)
                    grains.append(
                        (
                            q,
                            vel,
                            item.diameter_mm,
                            volume * phi * item.volume_fraction,
                            material,
                            item.mode,
                        )
                    )
                    u = (u + 0.381966011250105) % 1.0

        emit(ix, take, nominal, impact, 0.0)
        if split is not None:
            empty = np.zeros_like(split.fraction)
            emit(split.ix, split.fraction, empty, empty, split.section.thickness_mm)
        return np.array(grains, dtype=PARCEL), np.array(marrow, dtype=MARROW)

    def _contact(self, p0, p1, a, v, feed, args):
        dt, rpm = args["dt_s"], args["rpm"]
        m, h = self.mill, self.h
        r = m.radius
        span = (r + 0.5 * h) * max(1.0, m.aspect)
        lo = np.maximum(
            np.floor((np.minimum(p0, p1) - self.lo - span) / h).astype(int), 0
        )
        hi = np.minimum(
            np.ceil((np.maximum(p0, p1) - self.lo + span) / h).astype(int) + 1,
            self.shape,
        )
        if np.any(hi <= lo):
            return PhaseStep(**args, parcels=EMPTY)
        sl = tuple(map(slice, lo, hi))
        mask = self.solid[sl] & (self.wear[sl] < 1)
        if not mask.any():
            return PhaseStep(**args, parcels=EMPTY)
        # Slice first so that no whole-grid operations are needed per tick.
        delta = self.xyz[sl] - p1
        select = mask & (
            np.einsum("...i,...i->...", delta, delta) < (span + feed * dt) ** 2
        )
        if not select.any():
            return PhaseStep(**args, parcels=EMPTY)
        ix = tuple(j + k for j, k in zip(np.nonzero(select), lo))
        old = self.wear[ix]
        delta = delta[select]
        inv = 1 / m.aspect**2 - 1.0
        g1, r1 = _scaled(delta, a, inv)
        g0, r0 = _scaled(delta + v * dt, a, inv)
        limit = r + h * (0.5 - old)
        on = (r1 < limit) | (r0 < limit)
        if not on.any():
            return PhaseStep(**args, parcels=EMPTY)
        ix = tuple(j[on] for j in ix)
        delta, g0, g1, r0, r1, limit, old = (
            x[on] for x in (delta, g0, g1, r0, r1, limit, old)
        )
        price = self.work(ix)
        # Compression is a potential, including when the spindle is stopped.
        # Only this bulk penalty comes from the synthetic M0 stiffness.
        k = (2.6 / r * h**3) * price
        elastic, de = _elastic(g0, g1, r0, r1, limit, k * (1 - old))
        force = elastic.sum(0)
        normal_sum = float(_length(elastic).sum())
        moment = np.cross(delta + v * dt * 0.5, elastic).sum(0) * 0.001
        stored = float(de.sum())
        potential = np.maximum(0.0, limit - r1)

        def no_cut():
            e = PhaseStep(
                **args,
                parcels=EMPTY,
                force_n=tuple(force),
                moment_nm=tuple(moment),
                normal_n=normal_sum,
                elastic_delta_j=stored,
            )
            e.validate()
            return e

        if not rpm or not potential.any():
            return no_cut()

        normal = -g1 / np.maximum(_length(g1), 1.0e-15)[:, None]
        approach = -(normal @ v)
        omega = math.tau * rpm / 60
        tangent = np.cross(a, delta)
        radius = _length(tangent)
        # An axial voxel represents an unresolved circular patch: zero net
        # tangent at its centre, nonzero second moment and spindle torque.
        lever = np.maximum(radius, h / math.sqrt(6.0))
        tangent /= lever[:, None]
        edges = m.flutes(lever)
        nominal = np.maximum(0.0, approach) * (60000.0 / (rpm * edges))
        surface_m_s = omega * lever * 0.001
        u, ratio, shear = self.law.fields(nominal, surface_m_s)
        u *= price
        shear *= price
        # Extra reach is allowed only where there is actual uncut stock in
        # contact. An approaching but separated tool never initiates a crack.
        extension = np.where(
            potential > 0.0,
            np.clip((nominal - 150.0) * 0.001, 0.0, m.population.law.spacing_mm),
            0.0,
        )
        available = np.clip((potential + extension) / h, 0.0, 1.0 - old)
        # Residence time in revolutions increases with mineral fraction.
        # Marrow alone offers none and is gone at once.
        decay = np.maximum(m.turns * price * 60 / rpm, 1.0e-12)
        take = available * (-np.expm1(-dt / decay))
        # Avoid extracting energy on a retreat faster than the moving edge.
        feed_speed = (tangent @ v + ratio * approach) * 0.001
        take[surface_m_s + feed_speed <= 0.0] = 0.0
        if not take.any():
            return no_cut()
        q = take * h**3 / dt
        # dA=dQ/approach for a steady cut. Bound the rubbing patch by one
        # grid face during ramp-up, dwell or a change in feed direction.
        area = np.minimum(
            h * h, q / np.maximum(approach, 0.001 * rpm * edges / 60000.0)
        )
        cutting = u * q / surface_m_s
        sliding = shear * area
        ft = cutting + sliding
        self.demand_nm = float(lever @ ft) * 0.001
        self.demand_w = self.demand_nm * omega
        self.utilization = self.demand_nm / m.torque_limit(rpm)
        # Intermittent engagement under the torque-speed and power budget.
        # Scale material flux and contacting area together, then integrate
        # the wrench. Compression is NOT reduced by this motor limit.
        if self.utilization > 1:
            duty = 1.0 / self.utilization
            take *= duty
            q *= duty
            area *= duty
            ft = u * q / surface_m_s + shear * area
            self.saturated += 1
        torque = float(lever @ ft) * 0.001
        local_force = (normal * ratio[:, None] - tangent) * ft[:, None]
        force += local_force.sum(0)
        moment += np.cross(delta, local_force).sum(0) * 0.001
        moment -= a * (torque + float(a @ moment))
        work = dt * float(u @ q + (shear * area) @ surface_m_s + ft @ feed_speed)
        split = None
        if m.plate:
            split = breakthrough(
                self,
                ix,
                take,
                delta,
                np.maximum(0.0, local_force[:, 2] + elastic[:, 2]),
            )
        # A backlog is not an instantaneous chip. Allocate the excess
        # engagement to one edge with the same relaxation used for wear.
        impact = (
            np.maximum(0.0, potential - np.maximum(0.0, approach) * (dt + decay))
            * (-np.expm1(-1.0 / np.maximum(m.turns * edges * price, 1.0e-12)))
            * 1000.0
        )
        return self._finish(
            args,
            ix,
            take,
            nominal,
            impact,
            split,
            p1,
            a,
            v,
            omega,
            force,
            moment,
            normal_sum + float(ft @ ratio),
            float(ft.sum()),
            torque,
            work,
            stored=stored,
            potential=potential,
            old=old,
            k=k,
        )

    def _finish(
        self,
        args,
        ix,
        take,
        nominal,
        impact,
        split,
        p1,
        a,
        v,
        omega,
        force,
        moment,
        normal_n,
        tangential_n,
        torque,
        work,
        *,
        stored=0.0,
        potential=None,
        old=None,
        k=None,
    ):
        """Commit only a completed contact. Trial positions never emit debris."""
        h, m = self.h, self.mill
        parcels, marrow = self._emission(
            ix, take, nominal, impact, split, p1, a, v, omega
        )
        grain = kinetic_j(parcels)
        if split is not None:
            # Do not detach a panel without enough mechanical work to create
            # the new fracture faces, even if the local stress screen trips.
            plate = parcels["mode"] == Mechanism.PLATE
            demand = 6.0 * float(
                np.sum(parcels["volume_mm3"][plate] / parcels["diameter_mm"][plate])
            )
            if work < grain + demand * GC:
                split = None
                parcels, marrow = self._emission(
                    ix, take, nominal, impact, split, p1, a, v, omega
                )
                grain = kinetic_j(parcels)
        loss = take if split is None else take + split.detached
        remaining = np.maximum(0.0, 1.0 - old - loss) if k is not None else None
        volume = float(take.sum())
        if split is not None:
            volume += float(split.fraction.sum())
        released = (
            0.0
            if k is None
            else 0.5e-3
            * float(
                k
                @ (
                    (1.0 - old) * potential**2
                    - remaining * np.maximum(0.0, potential - loss * h) ** 2
                )
            )
        )
        surface = 6 * float(np.sum(parcels["volume_mm3"] / parcels["diameter_mm"]))
        fracture, heat = partition(work, grain, surface)
        event = PhaseStep(
            **args,
            parcels=parcels,
            marrow=marrow,
            force_n=tuple(force),
            moment_nm=tuple(moment),
            normal_n=normal_n,
            tangential_n=tangential_n,
            torque_nm=torque,
            removed_mm3=h**3 * volume,
            elastic_delta_j=stored - released,
            fracture_j=fracture,
            heat_j=heat + released,
        )
        event.validate()
        self._apply(ix, take)
        if split is not None:
            self._apply(split.ix, split.fraction)
            if self.first_break is None:
                self.first_break = event.time_s
            self.breaks.append(
                dict(
                    time_s=event.time_s,
                    thickness_mm=split.section.thickness_mm,
                    support=split.section.support,
                    load_n=split.load_n,
                    critical_n=split.section.threshold(m.strength_mpa),
                    bulk_mm3=h**3 * float(split.fraction.sum()),
                )
            )
        return event
