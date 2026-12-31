"""Conditional cutting and traction scales on the frictionless indentation fields.

This is post-processing, not a crack propagation law. Lengths mm, loads N,
stresses MPa. The meridians are zero-width, unhelical model cutting edges.
"""

import math

import numpy as np

from .dura_contact import RADIUS, facet_contact
from .flavum import Tube, STRESS_MPA
from .fluted import spaced

EDGES = 8
RPM = 60_000
GC = (1.0, 5.0, 20.0)  # assumed kJ/m^2, numerically equal to N/mm
MU = (0.05, 0.2)  # assumed sliding coefficients
WALL = Tube.thickness_mm


def edge_length(theta):
    """Integral of R * spaced(8, sin(theta)) on a full spherical cap."""
    t = np.asarray(theta)
    if not np.all((t >= 0) & (t <= math.pi / 2)):
        raise ValueError("Expected a polar angle on the lower hemisphere")
    through = float(spaced(EDGES, 0.0))
    pivot = np.minimum(t, math.asin(through / EDGES))
    return RADIUS * (through * pivot + EDGES * (np.cos(pivot) - np.cos(t)))


def meridians(patch, count=512):
    """Integrate edge lengths over azimuth on the actual intersected facets.

    Slice each triangle by a radial half-plane and the ball, then project
    the surviving segment onto the sphere. The direction rotates with the
    burr. Fractional edge counts mean an average over one revolution.
    """
    if type(count) is not int or count < 4:
        raise ValueError("Expected at least four meridians")
    tri = np.asarray(patch, dtype=float)
    if not np.isfinite(tri).all() or tri.ndim != 3 or tri.shape[1:] != (3, 3):
        raise ValueError("Expected ball-relative 3D faces")
    theta = (np.arange(count) + 0.5) * math.tau / count
    axis = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    # Avoid a double count if a meridian passes through a vertex.
    signed = np.einsum(
        "tji,ki->tjk", tri[:, :, :2], np.stack((-axis[:, 1], axis[:, 0]), axis=1)
    )
    pos = signed >= 0
    face, line = np.nonzero(pos.any(axis=1) & ~pos.all(axis=1))
    sign = pos[face, :, line]
    apex = np.argmax(sign != (sign.sum(axis=1) > 1)[:, None], axis=1)
    a = tri[face, apex]
    val = signed[face, apex, line]

    def intersection(side):
        other = (apex + side) % 3
        weight = val / (val - signed[face, other, line])
        q = a + weight[:, None] * (tri[face, other] - a)
        return np.column_stack(((q[:, :2] * axis[line]).sum(axis=1), -q[:, 2]))

    p = intersection(1)
    q = intersection(2)
    # Ensure that the radial coordinate increases along the segment.
    x, y = np.where(
        (q[:, 0] < p[:, 0])[:, None, None],
        np.stack((q, p), axis=1),
        np.stack((p, q), axis=1),
    ).transpose(1, 0, 2)
    dp = y - x
    den = (dp * dp).sum(axis=1)
    keep = (den > 1e-28) & (y[:, 0] > 0)
    x, dp, den = x[keep], dp[keep], den[keep]
    mid = -(x * dp).sum(axis=1) / den
    dsq = ((x + dp * mid[:, None]) ** 2).sum(axis=1)
    half = np.sqrt(np.maximum(0.0, RADIUS**2 - dsq) / den)
    cut = np.divide(-x[:, 0], dp[:, 0], out=np.zeros_like(mid), where=dp[:, 0] > 0)
    start = np.maximum.reduce((mid - half, cut, np.zeros_like(mid)))
    end = np.minimum(mid + half, 1)
    valid = end > start

    def polar(t):
        z = x[valid] + dp[valid] * t[valid, None]
        if np.any(z[:, 1] <= 0):
            raise ValueError("Contact extends above the modeled hemisphere")
        return np.arctan2(np.maximum(z[:, 0], 0.0), z[:, 1])

    left, right = polar(start), polar(end)
    lo, hi = np.minimum(left, right), np.maximum(left, right)
    return dict(
        total_mm=float(np.sum(edge_length(hi) - edge_length(lo)) / count),
        one_mm=float(RADIUS * np.sum(hi - lo) / count),
        area_mm2=float(math.tau * RADIUS**2 * np.sum(np.cos(lo) - np.cos(hi)) / count),
    )


def load_ratios(normal_n, length_mm):
    """Two transfers of the same contact load, not independent power sources."""
    if not 0 <= normal_n < math.inf or not 0 < length_mm < math.inf:
        raise ValueError("Expected finite load and a positive edge length")
    required = np.array(GC) * length_mm
    return dict(
        required_n=required.tolist(),
        normal_ratio=(normal_n / required).tolist(),
        slip_ratio=(normal_n * np.array(MU)[:, None] / required).tolist(),
    )


def bow(span_mm, pressure_mpa, head_mpa, axis, *, tension_n_mm=None):
    """One simply supported tensile strip, first sine mode.

    The span is unfolded. Bounds here apply only to this assumed strip.
    Compare a static load with undamped work done from rest to the first
    turning point. Either can exceed the unknown flute clearance.
    """
    from .dura_fibers import G0, ALPHA
    from scipy.optimize import brentq

    if (
        not 0 < span_mm < math.inf
        or not 0 <= pressure_mpa < math.inf
        or not 0 <= head_mpa < math.inf
        or axis not in (0, 1)
    ):
        raise ValueError("Invalid membrane span, traction or axis")
    g = G0[axis]
    a = ALPHA[axis]
    k = math.pi / span_mm
    # Use the circular pressure vessel hoop tension as an assumed initial
    # tension and a small-strain beam stiffness per unit width.
    d = 3 * g * WALL**3 / 12
    tension = head_mpa * Tube.radius_mm if tension_n_mm is None else tension_n_mm
    if not 0 <= tension < math.inf:
        raise ValueError("Expected nonnegative line tension")
    linear = tension + d * k * k

    def residual(w, energy):
        if w <= 0:
            return -2 * pressure_mpa / math.pi
        strain = (k * w) ** 2 / 4
        u = a * math.log1p(strain)
        if energy:
            density = 2 * g / a**2 * (math.expm1(u) + 2 * math.expm1(-u * 0.5))
            left = (linear * strain + WALL * density) / w
        else:
            stress = 2 * g / a * (math.expm1(u) - math.expm1(-u * 0.5)) / (1 + strain)
            left = k * k * w * (linear + WALL * stress) / 2
        return left - 2 * pressure_mpa / math.pi

    static, turn = (
        brentq(residual, 0.0, span_mm, args=(mode,), xtol=1e-15)
        for mode in (False, True)
    )
    # Modal kinetic energy per area = density * wall * w_dot^2 / 4
    # in MPa mm for displacement in mm and time in microseconds.
    # The substitution w = turn * sin(angle)^2 removes both endpoints.
    if pressure_mpa:
        from scipy.special import roots_legendre
        from .thermometry import PROPERTIES, Tissue

        density = PROPERTIES[Tissue.DURA].density
        points, weights = roots_legendre(24)
        angles = (points + 1) * math.pi / 4

        def time_element(z):
            w = turn * math.sin(z) ** 2
            kinetic = -residual(w, True) * w
            return turn * math.sin(2 * z) * math.sqrt(density * WALL / (4 * kinetic))

        time_us = float(
            math.pi / 4 * sum(w * time_element(u) for w, u in zip(weights, angles))
        )
    else:
        time_us = None
    return dict(static_mm=static, turn_mm=turn, relative=static / WALL, turn_us=time_us)


def friction_scale(force_n, arm_mm, area_mm2, rpm=RPM):
    """Work per unit area before friction and tissue share. Fz omega r / A."""
    if not (
        0 <= force_n < math.inf
        and 0 <= arm_mm < math.inf
        and 0 < area_mm2 < math.inf
        and 0 <= rpm < math.inf
    ):
        raise ValueError("Invalid sliding load, arm, area or speed")
    return 1e6 * force_n * (0.001 * arm_mm * math.tau * rpm / 60) / area_mm2


def pressure_samples(body, x, depth, subdivisions):
    """Normals, speed and traction evaluated at the same material points."""
    from .contact_field import rule

    ball = body.ball(depth)
    skin = body.skin
    idx = skin._select(x, ball)
    tri = x[skin.faces[idx]] - ball.point
    _, gap = facet_contact(tri, RADIUS)
    keep = gap > 0
    idx = idx[keep]
    tri = tri[keep]
    if not len(tri):
        raise ValueError("Expected nonempty contact")
    a, b, c = tri.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(normals, axis=1)
    normals /= 2 * area[:, None]
    rest = skin.area[idx] * len(skin.samples)
    w = rule(subdivisions)
    points = w @ tri
    dist = np.linalg.norm(points, axis=2)
    i, j = np.nonzero(dist < RADIUS)
    rho = np.linalg.norm(points[i, j, :2], axis=1)
    force = skin.penalty * (RADIUS - dist[i, j]) * rest[i] / len(w)
    axial = -points[i, j, 2] / dist[i, j]
    if not np.all(axial > 0):
        raise ValueError("Expected a lower-hemisphere contact")
    # Current thickness projected onto the facet normal, outer to corresponding
    # inner point, not a measured squeeze law.
    ring = body.tube.ring
    wall = x[ring[0].ravel()] - x[ring[-1].ravel()]
    delta = wall[skin.faces[idx]]
    thickness = np.einsum("ti,tji->tj", normals, delta)
    h = np.abs((w[j] * thickness[i]).sum(axis=1))
    # Initial line tension for the unsupported strip. Average each
    # material gauge through the thickness, then weight by its normal load.
    uv = w[j]
    material = np.einsum("ij,ijk->ik", uv, body.tube.sheet[skin.faces[idx[i]]])
    label = np.floor((material + 2) * 4).astype(int)
    if label.min() < 0 or label.max() >= 16:
        raise ValueError("Outside central material gauges")
    _, tensile = body.gauge.measure(body.solid, x)
    values = tensile[16 * label[:, 0] + label[:, 1]]
    line = WALL * np.average(np.maximum(values, 0), weights=force, axis=0)
    # Only the force-weighted moment arm is needed. No peak pressure.
    arm = float(np.average(rho, weights=force * axial))
    return tri, dict(
        integrated_n=float(force.sum()),
        loaded_tension_n_mm=line.tolist(),
        lever_mm=arm,
        normal_wall_mm=float(np.average(h, weights=force)),
        minimum_wall_mm=float(h.min()),
        integrated_axial_n=float(np.dot(force, axial)),
    )


def transfers(normal_n, length_mm):
    """Convert an assumed uniform line pull on the nominal wall into MPa."""
    out = load_ratios(normal_n, length_mm)
    drag = np.array(MU) * normal_n
    shear = drag / (WALL * length_mm)
    return dict(
        **out,
        drag_n=drag.tolist(),
        pull_mpa=shear.tolist(),
        pull_fraction=(shear[:, None] / STRESS_MPA).tolist(),
    )


def exposure(body, x, row, *, unsupported=True):
    """Read the smooth contact at this indentation, without changing equilibrium."""
    depth = row["depth_mm"]
    tri, samples = pressure_samples(body, x, depth, 32)
    _, coarse = pressure_samples(body, x, depth, 16)
    arc = meridians(tri, 1024)
    comparison = meridians(tri, 512)
    normal = row["reaction_n"][2]
    pressure = normal / row["area_mm2"]
    pitch = arc["area_mm2"] / arc["total_mm"]
    reach = samples["lever_mm"] / RADIUS
    counts = float(spaced(EDGES, reach))
    # Cell-scale pressures are not presumed to act over an entire groove.
    # These two uniform reloads are alternatives, never added together.
    sags = {}
    if unsupported:
        sags["head"] = [
            bow(pitch, body.pressure, body.pressure, axis) for axis in (0, 1)
        ]
        sags["loaded"] = [
            bow(pitch, pressure, body.pressure, axis, tension_n_mm=line)
            for axis, line in enumerate(samples["loaded_tension_n_mm"])
        ]
    return dict(
        depth_mm=depth,
        force_n=normal,
        area_mm2=row["area_mm2"],
        mean_mpa=pressure,
        projected=arc,
        pitch_mm=pitch,
        edges_at_lever=counts,
        pass_us=60e6 / RPM / counts,
        **samples,
        check=dict(edge_512_mm=comparison["total_mm"], lever_16_mm=coarse["lever_mm"]),
        bow=sags,
        all_edges=transfers(normal, arc["total_mm"]),
        one_edge=transfers(normal, arc["one_mm"]),
    )


def bounds(left, right):
    """Cross the two grids' extrema, including combinations not simulated."""
    if left["depth_mm"] != right["depth_mm"]:
        raise ValueError("Pair identical displacements")

    def extremes(get):
        return sorted([get(left), get(right)])

    f = extremes(lambda r: r["force_n"])
    a = extremes(lambda r: r["area_mm2"])
    arm = extremes(lambda r: r["lever_mm"])
    total = extremes(lambda r: r["projected"]["total_mm"])
    one = extremes(lambda r: r["projected"]["one_mm"])
    cases = []
    for i in (0, 1):
        cases.append(
            dict(
                force_n=f[i],
                lever_mm=arm[i],
                area_mm2=a[1 - i],
                total_mm=total[1 - i],
                one_mm=one[1 - i],
                power_per_mu_w=math.tau * RPM / 60 * f[i] * arm[i] * 0.001,
                flux_per_mu_w_m2=friction_scale(f[i], arm[i], a[1 - i]),
                all_edges=transfers(f[i], total[1 - i]),
                one_edge=transfers(f[i], one[1 - i]),
            )
        )
    return dict(depth_mm=left["depth_mm"], low=cases[0], high=cases[1])
