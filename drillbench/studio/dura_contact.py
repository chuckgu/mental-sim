"""Quasistatic indentation of the pressurized tube, with no tether or blade.

mm, N, MPa. Only the rigid sphere moves under displacement control. The
force is the derivative of minimized potential energy with respect to depth.
"""

import math

import numpy as np

from .contact_field import Skin, Tool
from .flavum import (
    CM_WATER_MPA,
    Experiment,
    Gauge,
    Tube,
    STRESS_MPA,
    STRAIN,
    fibre_response,
    inner_volume,
    pressure_matrix,
)
from .lamina import RADIUS

STIFFNESS = 25.0  # N/mm^3 per reference area, numerical penalty
SUBDIVISIONS = 8


class Indent:
    """Equilibrate the free closed tube first, then advance along -z."""

    def __init__(self, refinement, head_cm):
        if not 0 < head_cm < math.inf:
            raise ValueError("Expected a positive pressure difference")
        self.tube = t = Tube(refinement)
        self.solid = t.solid
        self.pressure = head_cm * CM_WATER_MPA
        self.skin = Skin(
            self.solid.points, t.outer, subdivisions=SUBDIVISIONS, penalty=STIFFNESS
        )
        self.gauge = Gauge(t)
        self.rest = self.solve(None, self.solid.points)
        crown = t.ring[0]
        apex = self.rest[crown[crown.shape[0] // 2, crown.shape[1] // 2]].copy()
        self.center = first_touch(self.skin, self.rest, apex)
        self.crown = self.center - [0.0, 0.0, RADIUS]
        self.zero_shift_mm = float(self.crown[2] - apex[2])

    def ball(self, depth):
        if not 0 <= depth < math.inf:
            raise ValueError("Expected a non-negative indentation")
        return Tool.ball(self.center - [0.0, 0.0, depth])

    def energy(self, x, depth):
        u, g, j = self.solid.energy(x)
        v, dv = inner_volume(x, self.tube.skin)
        u -= self.pressure * v
        g -= self.pressure * dv
        if depth is not None:
            c = self.skin.contact(x, self.ball(depth))
            u += c.energy_n_mm
            g += c.gradient
        return u, g, j

    def tangent(self, x, depth):
        k = self.solid.tangent(x) - self.pressure * pressure_matrix(x, self.tube.skin)
        if depth is not None:
            c = self.skin.contact(x, self.ball(depth), tangent=True)
            if c.tangent is not None:
                k += c.tangent
        return k

    # Same Newton iteration, line search and residual as the traction study.
    # Only the energy and tangent above are used. No cable is initialized.
    solve = Experiment.solve

    def path(self):
        x = prev = self.rest
        for j in range(31):
            depth = j / 10
            if j:
                prev, x = x, self.solve(depth, 2 * x - prev)
            yield depth, x


def facet_contact(triangles, radius):
    """Current area inside the ball and deepest penetration on each facet.

    The triangles are relative to the ball centre. Intersect their planes with
    the ball and integrate the resulting disk clipped to each triangle. Each
    boundary segment contributes either a signed triangle or a circular sector.
    This measurement does not depend on the penalty quadrature points.
    """
    if not 0 < radius < math.inf:
        raise ValueError("Expected a positive sphere radius")
    triangles = np.asarray(triangles, dtype=float)
    if (
        triangles.ndim != 3
        or triangles.shape[1:] != (3, 3)
        or not np.isfinite(triangles).all()
    ):
        raise ValueError("Expected finite 3D triangle coordinates")
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    size = np.linalg.norm(normals, axis=1)
    if np.any(size <= 0):
        raise ValueError("Degenerate facet")
    normals /= size[:, None]
    height = np.sum(a * normals, axis=1)
    # Triangle relative to the projected centre in its own plane.
    v = triangles - (height[:, None] * normals)[:, None, :]
    disk_sq = np.maximum(0, radius**2 - height**2)
    twice_area = np.zeros(len(a))
    nearest_sq = np.full(len(a), np.inf)
    inside = np.ones(len(a), dtype=bool)
    for i in range(3):
        start, end = v[:, i], v[:, (i + 1) % 3]
        vec = end - start
        dd = np.sum(vec * vec, axis=1)
        middle = -np.sum(start * vec, axis=1) / dd
        sign = np.sum(normals * np.cross(start, end), axis=1)
        inside &= sign >= 0
        closest = start + np.clip(middle, 0, 1)[:, None] * vec
        nearest_sq = np.minimum(nearest_sq, np.sum(closest**2, axis=1))
        half = np.sqrt(np.maximum(0, disk_sq - sign**2 / dd) / dd)
        lo, hi = np.clip(middle - half, 0, 1), np.clip(middle + half, 0, 1)
        left = start + lo[:, None] * vec
        right = start + hi[:, None] * vec
        theta_l = np.arctan2(sign * lo, np.sum(start * left, axis=1))
        theta_r = np.arctan2(sign * (1 - hi), np.sum(right * end, axis=1))
        twice_area += (theta_l + theta_r) * disk_sq + sign * (hi - lo)
    dist_sq = height**2 + np.where(inside, 0, nearest_sq)
    overlap = np.maximum(0.0, radius - np.sqrt(dist_sq))
    return np.where(overlap > 0, np.maximum(0, twice_area * 0.5), 0.0), overlap


def first_touch(skin, x, apex):
    """Raise the ball from the mid-node tangent until every facet is clear."""
    center = apex + [0.0, 0.0, RADIUS]
    idx = skin._select(x, Tool.ball(center))
    # The entire tissue is below the centre. Any facet outside the ball
    # at this height stays outside as the centre rises.
    faces = x[skin.faces[idx]]
    lo = center[2]
    hi = float(x[skin.nodes, 2].max()) + RADIUS + 1e-12
    while hi - lo > 1e-12:
        center[2] = (lo + hi) * 0.5
        if np.any(facet_contact(faces - center, RADIUS)[1] > 0):
            lo = center[2]
        else:
            hi = center[2]
    center[2] = hi
    return center


def contact_metrics(body, x, depth):
    """Integrate load over reference area, report pressure per deformed area."""
    ball = body.ball(depth)
    skin = body.skin
    idx = skin._select(x, ball)
    vertices = x[skin.faces[idx]] - ball.point
    area, gap = facet_contact(vertices, RADIUS)
    a, b, c = vertices.transpose(1, 0, 2)
    current_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    jac = current_area / (skin.area[idx] * len(skin.samples))
    # The numerical contact law is linear in penetration on each facet.
    peak_pressure = skin.penalty * gap / jac
    distance = np.linalg.norm(skin.samples @ vertices, axis=2)
    normal = skin.penalty * np.maximum(0.0, RADIUS - distance) * skin.area[idx, None]
    load = skin.contact(x, ball)
    return dict(
        reaction_n=load.force_n.tolist(),
        normal_n=float(np.sum(normal)),
        area_mm2=float(area.sum()),
        area_quadrature_mm2=float(
            np.sum((normal > 0) * current_area[:, None]) / len(skin.samples)
        ),
        peak_mpa=float(peak_pressure.max(initial=0.0)),
        overlap_mm=float(gap.max(initial=0.0)),
        overlap_sample_mm=load.overlap_mm,
    )


def measure(body, x, depth):
    """Element maxima, plus the same fixed-location averages as in traction."""
    potential, gradient, j = body.energy(x, depth)
    strain, stress = fibre_response(body.solid, x)
    elongation = strain.max(axis=0)
    tension = stress.max(axis=0)
    force_residual = float(np.max(np.abs(gradient.ravel()[body.solid.free])))
    row = contact_metrics(body, x, depth)
    if (
        j <= 0
        or force_residual >= 1e-9
        or row["overlap_mm"] >= body.tube.thickness_mm / 20
    ):
        raise ArithmeticError(f"Unresolved indentation at {depth} mm")
    return dict(
        depth_mm=depth,
        **row,
        stress_mpa=tension.tolist(),
        stress_fraction=(tension / STRESS_MPA).tolist(),
        stretch=(1 + elongation).tolist(),
        strain_fraction=(elongation / STRAIN).tolist(),
        gauge_mpa=(body.gauge.weights @ stress).max(axis=0).tolist(),
        gauge_strain=(body.gauge.weights @ strain).max(axis=0).tolist(),
        residual_n=force_residual,
        potential_nmm=potential,
        min_j=j,
    )
