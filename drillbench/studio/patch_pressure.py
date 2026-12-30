"""Conservative loading from a pressure jump over a fixed projected square.

The exposed patch must remain a graph, z(x,y). Integrate its height piecewise
exactly, including partially illuminated faces. All geometry is in mm.
"""

from dataclasses import dataclass
import math
import numpy as np
from scipy import sparse
from .hydraulics import MMHG_PA


class ProjectionError(ValueError):
    """No single surface is available over the complete patch."""


@dataclass(frozen=True, slots=True)
class Integral:
    height_mm3: float
    gradient: np.ndarray
    hessian: sparse.csr_matrix | None

    def load_n(self, pressure_mmhg):
        if not math.isfinite(pressure_mmhg):
            raise ValueError("Invalid pressure difference")
        return -(pressure_mmhg * MMHG_PA * 1.0e-6) * self.gradient


def _clip(xy, walls):
    """Polygon in CCW order with each vertex's original three shape weights."""
    polygon = list(np.column_stack([xy, np.eye(3)]))
    for axis, bound, normal in walls:
        if not polygon:
            break
        result = []
        a = polygon[-1]
        for b in polygon:
            da = (a[axis] - bound) * normal
            db = (b[axis] - bound) * normal
            if da * db < 0.0:
                corner = a + da / (da - db) * (b - a)
                corner[axis] = bound
                result.append(corner)
            if db <= 0.0:
                result.append(b)
            a = b
        polygon = result
    return polygon


def _integrals(polygon, walls, tangent):
    area = np.zeros(3)
    edge = np.zeros((3, 3, 3)) if tangent else None
    if len(polygon) < 3:
        return area, edge
    a = polygon[0]
    for b, c in zip(polygon[1:-1], polygon[2:], strict=True):
        u, v = b[:2] - a[:2], c[:2] - a[:2]
        area += (u[0] * v[1] - u[1] * v[0]) / 6.0 * (a[2:] + b[2:] + c[2:])
    if tangent:
        a = polygon[-1]
        for b in polygon:
            for axis, bound, normal in walls:
                if a[axis] == bound and b[axis] == bound:
                    # Integral of N_i N_j along a fixed edge, times outward normal.
                    w, z = a[2:], b[2:]
                    length = abs(a[1 - axis] - b[1 - axis])
                    edge[:, :, axis] += (
                        normal
                        * length
                        / 6.0
                        * (np.outer(w + z, w + z) + np.outer(w, w) + np.outer(z, z))
                    )
            a = b
    return area, edge


class Patch:
    def __init__(self, faces, centre=(0.0, 0.0), side_mm=3.0):
        f = np.asarray(faces)
        at = np.asarray(centre, float)
        if (
            not 0.0 < side_mm < math.inf
            or at.shape != (2,)
            or not np.isfinite(at).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or f.dtype.kind not in "iu"
            or not len(f)
            or f.min() < 0
        ):
            raise ValueError("Invalid surface or pressure patch")
        self.f = f
        self.left = at - 0.5 * side_mm
        self.right = at + 0.5 * side_mm
        self.area = side_mm**2
        self.walls = tuple(
            (k, box[k], normal)
            for k in range(2)
            for box, normal in ((self.left, -1.0), (self.right, 1.0))
        )
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        pairs, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        if (count > 2).any():
            raise ProjectionError("Overlaid faces")
        self.free_edge = pairs[count == 1]

    def _boundary(self, points):
        """No free edge can enter the open square, including a partly exposed hole."""
        x, y = points[self.free_edge, :2].transpose(1, 0, 2)
        t0 = np.zeros(len(x))
        t1 = np.ones(len(x))
        for k in range(2):
            d = y[:, k] - x[:, k]
            still = abs(d) < 1.0e-14
            outside = (x[:, k] <= self.left[k]) | (x[:, k] >= self.right[k])
            t1[still & outside] = 0.0
            u = ~still
            a = (self.left[k] - x[u, k]) / d[u]
            b = (self.right[k] - x[u, k]) / d[u]
            t0[u] = np.maximum(t0[u], np.minimum(a, b))
            t1[u] = np.minimum(t1[u], np.maximum(a, b))
        if (t0 < t1 - 1.0e-12).any():
            raise ProjectionError("An exposed sheet edge enters the patch")

    def integrate(self, points, *, tangent=False):
        x = np.asarray(points, float)
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or len(x) <= self.f.max()
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid membrane coordinates")
        self._boundary(x)
        xy = x[self.f, :2]
        keep = ((xy.min(axis=1) < self.right) & (xy.max(axis=1) > self.left)).all(
            axis=1
        )
        faces = self.f[keep]
        tri = x[faces]
        a, b, c = tri.transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        signed = n[:, 2].copy()
        if (signed <= 1.0e-13).any():
            raise ProjectionError("Folded projected face in the window")
        n /= signed[:, None]
        weights = np.zeros((len(faces), 3))
        edges = np.zeros((len(faces), 3, 3, 3)) if tangent else None
        for i, p in enumerate(tri):
            poly = _clip(p[:, :2], self.walls)
            weights[i], edge = _integrals(poly, self.walls, tangent)
            if tangent:
                edges[i] = edge
        if not math.isclose(
            float(weights.sum()), self.area, abs_tol=1.0e-11, rel_tol=1.0e-11
        ):
            raise ProjectionError("Incomplete pressure support")
        height = float(np.sum(weights * tri[:, :, 2]))
        grad = np.zeros_like(x)
        np.add.at(grad, faces, weights[:, :, None] * n[:, None, :])
        hess = None
        if tangent:
            # Differentiate in the moving triangle. The fixed square cuts
            # off flux through its sides, even on a sloping planar face.
            diff = tri[:, [1, 2, 0]] - tri[:, [2, 0, 1]]
            g = np.zeros_like(tri)
            g[:, :, 0] = diff[:, :, 1] / signed[:, None]
            g[:, :, 1] = -diff[:, :, 0] / signed[:, None]
            span = np.einsum("na,njb->njab", n, g)
            skew = span - span.swapaxes(-1, -2)
            blocks = np.einsum("ni,njab->niajb", weights, skew) - np.einsum(
                "na,nijb->niajb", n, edges
            )
            dof = (3 * faces[:, :, None] + np.arange(3)).reshape(-1, 9)
            ii = np.repeat(dof, 9, axis=1).ravel()
            jj = np.tile(dof, (1, 9)).ravel()
            hess = sparse.coo_matrix(
                (blocks.ravel(), (ii, jj)), shape=(x.size, x.size)
            ).tocsr()
            hess.eliminate_zeros()
        return Integral(height, grad, hess)

    def heights(self, points):
        """Exact extrema on the clipped triangles, after checking coverage."""
        x = np.asarray(points, float)
        self.integrate(x)
        tri = x[self.f]
        xy = tri[:, :, :2]
        keep = ((xy.min(1) < self.right) & (xy.max(1) > self.left)).all(1)
        heights = []
        for p in tri[keep]:
            polygon = _clip(p[:, :2], self.walls)
            if len(polygon) >= 3:
                heights.extend(np.array(polygon)[:, 2:] @ p[:, 2])
        return float(min(heights)), float(max(heights))
