"""Dural wall bonded around an opening, and a separate rim clearance model."""

import math

import numpy as np

from .dura_contact import Indent, Skin, RADIUS, measure
from .dura_edge import WALL

RIM_STIFFNESS = 500.0  # N/mm³, chosen to resolve high loads, not a material law
RIM_RULE = 12


class Supported(Indent):
    """Immobilize only the dorsal outer face outside the hole after inflation."""

    def __init__(self, refinement, *, bonded=True, stiffness=RIM_STIFFNESS):
        super().__init__(refinement, 15.3)
        self.skin = Skin(
            self.solid.points, self.tube.outer, subdivisions=RIM_RULE, penalty=stiffness
        )
        indices = self.tube.ring[0].ravel()
        pts = self.rest[indices]
        outside = np.linalg.norm(pts[:, :2], axis=1) >= RADIUS
        self.attached = indices[(pts[:, 2] > 0) & outside & bonded]
        locked = (3 * self.attached[:, None] + np.arange(3)).ravel()
        self.solid.free = np.setdiff1d(self.solid.free, locked)

    def contact_path(self):
        # Resolve the rapid rise of force near failure with a smaller step.
        x = self.rest
        prev = x
        previous_step = 5
        for j in [*range(0, 71, 5), *range(71, 151)]:
            if j:
                step = 5 if j <= 70 else 1
                y = x + (step / previous_step) * (x - prev)
                prev, x = x, self.solve(j / 100, y)
                previous_step = step
            row = measure(self, x, j / 100)
            yield row, x
            if (
                max(*row["stress_fraction"], *row["strain_fraction"]) >= 1
                or row["reaction_n"][2] >= 5
            ):
                return
        raise ArithmeticError(
            "No tensile limit or 5 N reaction in the prescribed interval"
        )


def clearance(hole_radius_mm, offset_mm, z_mm):
    """Minimum surface-to-circular-edge distance for a sphere inside a bore."""
    if not 0 <= offset_mm < hole_radius_mm < math.inf or not math.isfinite(z_mm):
        raise ValueError("Invalid circular rim")
    return math.hypot(hole_radius_mm - offset_mm, z_mm) - RADIUS


def pinch_length(gap_mm, wall_mm=WALL):
    """One-sided meridional arc adjacent to a straight wall at the equator."""
    if not 0 <= gap_mm < math.inf or not 0 < wall_mm < RADIUS:
        raise ValueError("Expected non-intersecting solids and a thin wall")
    if gap_mm >= wall_mm:
        return 0.0
    return RADIUS * math.acos(1 - (wall_mm - gap_mm) / RADIUS)


def limit_ratio(row):
    return max(*row["stress_fraction"], *row["strain_fraction"])


def first_limit(rows):
    """Do not extrapolate an intact tissue curve beyond its first limit."""
    from .flavum import STRESS_MPA, STRAIN

    hit = next((i for i, r in enumerate(rows) if limit_ratio(r) >= 1.0), None)
    if hit is None:
        return None
    if not hit or hit != len(rows) - 1:
        raise ValueError("Expected one terminal tensile bracket")
    a, b = rows[-2:]
    # Test the individual axes, not an interpolation of a changing maximum.
    candidates = []
    for key in ("stress_fraction", "strain_fraction"):
        for j, axis in enumerate(("axial", "hoop")):
            lo, hi = a[key][j], b[key][j]
            if hi >= 1:
                candidates.append(((1 - lo) / (hi - lo), key, axis))
    f, key, axis = min(candidates)

    def interpolate(values):
        return values[0] + f * (values[1] - values[0])

    d = [r["depth_mm"] for r in (a, b)]
    force = [r["reaction_n"][2] for r in (a, b)]
    gauge_ratio = max(
        np.max(b["gauge_mpa"] / STRESS_MPA), np.max(b["gauge_strain"] / STRAIN)
    )
    return dict(
        quantity=key,
        axis=axis,
        depth_bracket_mm=d,
        force_bracket_n=force,
        depth_mm=interpolate(d),
        force_n=interpolate(force),
        last_gauge_ratio=float(gauge_ratio),
    )


def force_sweep(min_length, max_length):
    """Hypothetical support for a given blade length interval, not force vs gap."""
    from .dura_edge import transfers

    if not 0 < min_length <= max_length < math.inf:
        raise ValueError("A loading length must be positive")
    return [
        dict(applied_n=f, low=transfers(f, max_length), high=transfers(f, min_length))
        for f in range(1, 6)
    ]


def pinch_cases(thickness):
    """If a layer is present and trapped, one local edge can carry the load."""
    if not 0 < min(thickness) <= max(thickness) < RADIUS:
        raise ValueError("Invalid wall dimensions")
    trials = []
    for gap in (0.0, 0.05, 0.10, 0.15, WALL, 0.2):
        nominal = pinch_length(gap)
        lower, upper = sorted(pinch_length(gap, w) for w in thickness)
        trials.append(
            dict(
                gap_mm=gap,
                nominal_mm=nominal,
                loaded_mm=[lower, upper],
                initial=force_sweep(nominal, nominal) if nominal else None,
                deformed=force_sweep(lower, upper) if lower else None,
            )
        )
    return trials
