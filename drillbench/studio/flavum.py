"""CPU traction experiment on a dural tube, in mm, N and MPa.

One tension-only connection joins a prescribed fragment to a finite patch.
The tube, its fluid pressure load and the attachment move together. No fracture
law, clinical threshold, task policy or endoscopic image is implemented here.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse

from .dura_fibers import Reinforced, unit
from .tetra_mesh import Elastic, Fixture, bricks, orient
from .tetra_solid import Solid, descent

# Human strip means in longitudinal-posterior, circumferential order.
STRESS_MPA = np.array([16.73, 2.21])
STRAIN = np.array([0.2828, 0.8250])
NOISE_N = 0.05
CM_WATER_MPA = 98.0665e-6


def inner_volume(x, skin):
    """Closed liquid volume and its gradient, triangles face out of liquid."""
    a, b, c = x[skin].transpose(1, 0, 2)
    ab = np.cross(a, b)
    v = np.sum(ab * c) / 6
    normals = ab + np.cross(b, c) + np.cross(c, a)
    # Equal shares of vector area. This identity needs the two closed caps.
    g = np.zeros_like(x)
    for indices in skin.T:
        np.add.at(g, indices, normals)
    return float(v), g / 6


def pressure_matrix(x, skin):
    """Hessian of the signed volume. -p times this is the load stiffness."""
    a, b, c = skin.T
    start = np.concatenate((a, b, c))
    end = np.concatenate((b, c, a))
    u, v, w = x[np.concatenate((c, a, b))].T / 6.0
    # d(b cross c)/db equals minus the skew matrix of c.
    p = np.array([1, 2, 0])
    off = np.arange(3)
    entries = np.column_stack((w, u, v))
    i = (3 * start[:, None] + off).ravel()
    j = (3 * end[:, None] + p).ravel()
    ii = (3 * start[:, None] + p).ravel()
    jj = (3 * end[:, None] + off).ravel()
    h = sparse.coo_matrix(
        (np.r_[entries.ravel(), -entries.ravel()], (np.r_[i, ii], np.r_[j, jj])),
        shape=(x.size, x.size),
    ).tocsr()
    return h + h.T


def cable(vector, rest_mm, stiffness):
    """Tension only, with the current (not initial) direction of traction."""
    length = np.linalg.norm(vector)
    extension = length - rest_mm
    if extension <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    direction = vector / length
    f = stiffness * extension
    k = (f * np.eye(3) + stiffness * rest_mm * np.outer(direction, direction)) / length
    return float(0.5 * extension * f), f * direction, k


def fibre_response(solid, x):
    """Engineering strain and nominal tensile stress on each material axis.

    Include both the isotropic matrix and the derivative of the additional
    fibre energy. In a uniaxial strip the result is force per original area.
    """
    b = solid.base
    f, _, cof, beta = b._terms(x)
    piola = b.mu * f + beta[:, None, None] * cof
    cell, _, _, direction, _, p, _ = solid._active(x)
    # _active contains only tensile axes, in element-major order.
    vectors, stretch = solid._current(x)
    values = solid.axes[stretch > solid.engage]
    np.add.at(
        piola,
        cell,
        (p / b.volume[cell])[:, None, None]
        * direction[:, :, None]
        * values[:, None, :],
    )
    traction = solid.axes @ piola.transpose(0, 2, 1)
    return stretch - 1, (vectors * traction).sum(axis=2) / stretch


def _stations(edge, n):
    # Uniform 0.25/n in a fixed 4 mm window. Grade to the remote supports.
    major = [
        0.0,
        *np.arange(0.25, 2.01, 0.25),
        2.375,
        2.875,
        3.625,
        4.625,
        6.0,
        8.0,
        10.0,
    ]
    if edge > 12:
        major += [12.0, 14.0]
    major.append(edge)
    values = np.interp(
        np.arange((len(major) - 1) * n + 1) / n, np.arange(len(major)), major
    )
    return np.r_[-values[:0:-1], values]


def _faces(cells, selected):
    # A tetrahedron can only place three vertices on a cylindrical boundary.
    keep = selected[cells]
    return cells[keep & (keep.sum(axis=1) == 3)[:, None]].reshape(-1, 3)


def _skin(points, cells, inside):
    mask = np.zeros(len(points), bool)
    mask[inside] = True
    inner = _faces(cells, mask)
    a, b, c = points[inner].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    flip = (normal[:, [0, 2]] * a[:, [0, 2]]).sum(axis=1) < 0
    inner[flip] = inner[flip, ::-1]
    # Increasing angle (x=R sin, z=R cos) gives a +y cap normal.
    ends = []
    for ring in (inside[0, ::-1], inside[-1]):
        ends.append(
            np.column_stack((np.repeat(ring[0], len(ring) - 2), ring[1:-1], ring[2:]))
        )
    return np.vstack([inner, *ends])


class Tube:
    """Fixed end rings and periodic seam on the ventral side of a hollow tube."""

    radius_mm = 5.0
    thickness_mm = 0.171
    length_mm = 24.0

    def __init__(self, n=1):
        if type(n) is not int or n not in (1, 2):
            raise ValueError("Expected refinement 1 or 2")
        self.n = n
        r = self.radius_mm
        arc = _stations(np.pi * r, n)[:-1]
        axis = _stations(self.length_mm / 2, n)
        depth = np.linspace(r, r - self.thickness_mm, n + 1)
        rad, y, s = np.meshgrid(depth, axis, arc, indexing="ij")
        self.ring = np.arange(rad.size, dtype=np.int32).reshape(rad.shape)
        p = np.column_stack(
            ((rad * np.sin(s / r)).ravel(), y.ravel(), (rad * np.cos(s / r)).ravel())
        )
        self.sheet = np.column_stack((s.ravel(), y.ravel()))
        periodic = np.concatenate((self.ring, self.ring[:, :, :1]), axis=2)
        cells = orient(p, bricks(periodic))
        fixed = abs(p[:, 1]) == self.length_mm / 2
        mesh = Fixture(p, cells, fixed, density_kg_m3=1174.0)
        self.skin = _skin(p, cells, self.ring[-1])
        self.outer = _faces(cells, np.arange(len(p)) < self.ring[0].size)
        axial = np.broadcast_to([0.0, 1.0, 0.0], (len(cells), 3))
        hoop = unit(np.cross(axial, p[cells].mean(axis=1)))
        self.solid = Reinforced(
            Solid(mesh, Elastic()), np.stack((axial, hoop), axis=1), 0.0
        )

    def attachment(self, width_mm):
        """Integrate the linear surface shape functions over the root patch."""
        if width_mm not in (0.5, 1.0, 2.0):
            raise ValueError("Expected a supported attachment width")
        inside = (abs(self.sheet) <= width_mm / 2).all(axis=1)
        tri = self.outer[inside[self.outer].all(axis=1)]
        edge = self.sheet[tri[:, 1:]] - self.sheet[tri[:, :1]]
        areas = 0.5 * abs(np.linalg.det(edge))
        if abs(areas.sum() - width_mm**2) > 1e-10:
            raise ValueError("Incomplete attachment")
        return np.bincount(
            tri.ravel(), np.repeat(areas / (3 * areas.sum()), 3), minlength=len(inside)
        )


class Gauge:
    """Fixed 0.25 mm square material gauges, averaged over wall thickness."""

    def __init__(self, tube):
        b = tube.solid.base
        ref = tube.sheet[b.cells]
        local = (abs(ref) <= 2).all(axis=(1, 2))
        where = np.flatnonzero(local)
        idx = np.floor((ref[local].mean(axis=1) + 2) * 4).astype(int)
        rows = 16 * idx[:, 0] + idx[:, 1]
        raw = sparse.coo_matrix(
            (b.volume[where], (rows, where)), shape=(256, len(ref))
        ).tocsr()
        self.weights = sparse.diags(1 / np.asarray(raw.sum(axis=1)).ravel()) @ raw
        # Verify that the unfolded projected area is the same on both grids.
        tri = tube.outer[(abs(tube.sheet[tube.outer]) <= 2).all(axis=(1, 2))]
        verts = tube.sheet[tri]
        sq = np.floor((verts.mean(axis=1) + 2) * 4).astype(int)
        area = 0.5 * abs(np.linalg.det(verts[:, 1:] - verts[:, :1]))
        self.areas = np.bincount(16 * sq[:, 0] + sq[:, 1], area, minlength=256).reshape(
            16, 16
        )

    def measure(self, solid, x):
        strain, stress = fibre_response(solid, x)
        return self.weights @ strain, self.weights @ stress


@dataclass(frozen=True, slots=True)
class Pull:
    """One fragment path. Width and spring stiffness are scenario assumptions."""

    width_mm: float = 1.0
    angle_deg: float = 0.0
    gap_mm: float = 4.66
    caudal_mm: float = 3.75
    stiffness_n_mm: float = 1.0
    head_cm: float = 15.3

    def __post_init__(self):
        if self.width_mm not in (0.5, 1.0, 2.0) or self.angle_deg not in (0.0, 45.0):
            raise ValueError("Unknown attachment or direction")
        a = (self.gap_mm, self.caudal_mm, self.stiffness_n_mm, self.head_cm)
        if (
            not all(map(math.isfinite, a))
            or min(a) < 0
            or not self.gap_mm
            or not self.stiffness_n_mm
        ):
            raise ValueError("Expected finite physical inputs")


def _projection(x):
    # Public calibration only. Place the preloaded dome below a 6 mm lamina,
    # a 4.4 mm fragment and the posterior gap. This does not render visibility.
    from .eye import pixel

    return pixel(x)


def in_view(pixels):
    """Check the calibrated circular stop, not tissue or tool occlusion."""
    from .eye import inside

    mask = inside()
    x, y = np.rint(pixels).astype(int).T
    ok = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    ok[ok] = mask[y[ok], x[ok]]
    return ok


class Experiment:
    """Quasistatic wall and attached fragment. Fixed ends, open pressure reservoir."""

    def __init__(self, tube, pull):
        self.tube = tube
        self.pull = pull
        self.solid = tube.solid
        self.gauge = Gauge(tube)
        self.patch = tube.attachment(pull.width_mm)
        self.nodes = np.flatnonzero(self.patch)
        self.w = self.patch[self.nodes]
        self.map = sparse.kron(
            sparse.csr_matrix(self.patch[None]), sparse.eye(3), format="csr"
        )
        self.pressure = pull.head_cm * CM_WATER_MPA
        t = math.radians(pull.angle_deg)
        self.direction = np.array([0.0, math.sin(t), math.cos(t)])
        self.baseline = self.solve(None, self.solid.points)
        self.anchor = self.w @ self.baseline[self.nodes]
        self.rest = np.array([0.0, pull.caudal_mm, pull.gap_mm])
        self.length = np.linalg.norm(self.rest)
        # Midline and two flanks beyond the attachment in material coordinates.
        outer = tube.ring[0].ravel()
        self.landmarks = np.array(
            [
                outer[np.argmin(np.sum((tube.sheet[outer] - [s, 0.0]) ** 2, axis=1))]
                for s in (0, -1.5, 1.5)
            ]
        )
        self.shift = self.baseline[self.landmarks[0]] + [
            0.0,
            0.0,
            6.0 + 4.4 + pull.gap_mm,
        ]
        self.image0 = _projection(self.baseline[self.landmarks[1:]] - self.shift)
        self.trackable = in_view(self.image0)

    def link(self, x, travel):
        if travel is None:
            return 0.0, np.zeros(3), np.zeros((3, 3))
        if not math.isfinite(travel) or travel < 0:
            raise ValueError("Expected nonnegative travel")
        delta = self.w @ x[self.nodes] - self.anchor
        return cable(
            self.rest + self.direction * travel - delta,
            self.length,
            self.pull.stiffness_n_mm,
        )

    def energy(self, x, travel):
        u, g, j = self.solid.energy(x)
        v, dv = inner_volume(x, self.tube.skin)
        e, f, _ = self.link(x, travel)
        g -= self.pressure * dv
        g[self.nodes] -= self.w[:, None] * f
        return u - self.pressure * v + e, g, j

    def tangent(self, x, travel):
        h = self.solid.tangent(x)
        if self.pressure:
            h -= self.pressure * pressure_matrix(x, self.tube.skin)
        _, _, k = self.link(x, travel)
        if k.any():
            h += self.map.T @ sparse.csr_matrix(k) @ self.map
        return h

    def solve(self, travel, previous):
        free = self.solid.free
        x = previous.copy()
        for _ in range(60):
            energy, g, _ = self.energy(x, travel)
            r = g.ravel()[free]
            norm = np.max(abs(r))
            if norm < 1e-9:
                return x
            a = self.tangent(x, travel)[free][:, free].tocsc()
            step = descent(a, -r)
            slope = step @ r
            for i in range(26):
                scale = 2.0**-i
                y = x.copy()
                y.ravel()[free] += scale * step
                try:
                    z, t, _ = self.energy(y, travel)
                except ValueError:
                    continue
                if z <= energy + 1e-4 * scale * slope or (
                    z <= energy + 1e-12 and np.max(abs(t.ravel()[free])) < 0.6 * norm
                ):
                    x = y
                    break
            else:
                raise ArithmeticError(
                    f"Line search failed at {travel} mm, residual {norm} N"
                )
        raise ArithmeticError(
            f"Equilibrium not reached at {travel} mm, residual {norm} N"
        )

    def observe(self, x, travel):
        u, g, j = self.energy(x, travel)
        _, force, _ = self.link(x, travel)
        tension = float(np.linalg.norm(force))
        strain, stress = self.gauge.measure(self.solid, x)
        pose = x[self.landmarks]
        px = _projection(pose[1:] - self.shift)
        drift = np.linalg.norm(px - self.image0, axis=1)
        seen = self.trackable & in_view(px)
        root = (np.arange(16) + 0.5) * 0.25 - 2.0
        loaded = abs(root) < self.pull.width_mm / 2
        under = np.outer(loaded, loaded).ravel()
        return dict(
            travel_mm=travel,
            tension_n=tension,
            wrist_noise_multiples=tension / NOISE_N,
            along_n=float(force @ self.direction),
            vector_n=force.tolist(),
            lift_mm=float((self.w @ x[self.nodes] - self.anchor)[2]),
            crown_mm=float(pose[0, 2] - self.baseline[self.landmarks[0], 2]),
            link_strain=tension / (self.pull.stiffness_n_mm * self.length),
            in_frame=seen.tolist(),
            motion_px=drift.tolist(),
            apparent_px=float(drift[seen].max()) if seen.any() else None,
            mean_stress_mpa=stress[under].mean(axis=0).tolist(),
            mean_strain=strain[under].mean(axis=0).tolist(),
            stress_mpa=stress.max(axis=0).tolist(),
            strain=strain.max(axis=0).tolist(),
            potential_nmm=u,
            min_j=j,
            residual_n=float(np.max(abs(g.ravel()[self.solid.free]))),
        )
