"""Map a compliant inlet to the wet faces of a vertical suction cannula.

A gap can be smaller than the fluid pitch. The mechanical opening belongs
to the surface model. This stencil only distributes the resulting outflow.
"""

from dataclasses import dataclass
import math
import numpy as np

from .current import BORE, OUTER, FREE, TUBE
from .mouth_patch import _project, upper_faces


PLANE_MM = -6.75


class Bed:
    """A backed synthetic patch beneath the cleared bone aperture."""

    def __init__(self, access, surface):
        if access.gap_mm < OUTER:
            raise ValueError("Not enough clearance for the cannula")
        self.access = access
        self.surface = surface
        tissue = surface.spring.mode.tissue
        faces = upper_faces(tissue)
        x, y, z = access.box.xyz
        grid = np.stack(np.broadcast_arrays(x[:, :, 0], y[:, :, 0]), axis=-1)
        ids, w, top = _project(tissue.rest, faces, grid.reshape(-1, 2))
        hit = np.isfinite(top)
        self.ij = np.nonzero(hit.reshape(grid.shape[:2]))
        self.base = (top[hit] - surface.top) + PLANE_MM
        self.ids = ids[hit]
        self.weights = w[hit]
        self.z = z.ravel()

    def heights(self, y):
        surf = self.surface
        if y.shape != surf.axis.shape or not np.isfinite(y).all():
            raise ValueError("Invalid surface positions")
        # The original spring shape continues outside the retained nodes.
        dz = (surf.dual @ y) * surf.spring.mode.phi[:, 2]
        dz[surf.nodes] = y
        return self.base + (dz[self.ids] * self.weights).sum(axis=1)

    def mask(self, y):
        top = self.heights(y)
        stock = self.access.stock
        i, j = self.ij
        covered = top[:, None] >= self.z[None, 1:-1]
        if np.any(stock[i, j, 1:-1] & covered):
            raise ValueError("The lifted tissue intersects the remaining bone")
        solid = stock.copy()
        solid[i, j, 1:-1] |= covered
        return solid


@dataclass(frozen=True, slots=True)
class PortMap:
    index: np.ndarray
    sign: np.ndarray
    fraction: np.ndarray
    max_offset_mm: float

    def weights(self, opened):
        if (
            opened.shape != (self.fraction.shape[1],)
            or not np.isfinite(opened).all()
            or np.any((opened < 0.0) | (opened > 1.0))
        ):
            raise ValueError("Expected one fractional opening per sector")
        total = opened.sum()
        if not total:
            return np.zeros(len(self.index))
        return self.fraction @ (opened / total)

    def side_share(self, opened):
        return float(self.weights(opened)[self.index[:, 3] != 2].sum())


def _wet_faces(kind, box, z):
    # Index is the lower cell on the positive-axis face. Opposite sides
    # of the tube give opposite outward signs. Only look near the mouth.
    h = box.pitch
    a = np.array([0.0, 0.0, z])
    reach = np.array([OUTER + h, OUTER + h, 2 * h])
    lo = np.maximum(1, np.floor((a - reach - box.lower) / h).astype(int))
    hi = np.minimum(
        np.array(box.shape) - 1, np.ceil((a + reach - box.lower) / h).astype(int) + 2
    )
    section = kind[tuple(slice(x, y) for x, y in zip(lo, hi))]
    out = []
    for d in range(3):
        u = np.swapaxes(section, 0, d)
        sign = ((u[:-1] == FREE) & (u[1:] == TUBE)).astype(np.int32)
        if d != 2:
            sign -= ((u[:-1] == TUBE) & (u[1:] == FREE)).astype(np.int32)
        signed = np.swapaxes(sign, 0, d)
        ix = np.argwhere(signed)
        xyz = box.lower + (ix + lo - 0.5 + np.eye(3)[d] * 0.5) * h
        xyz[:, 2] -= z
        if d == 2:
            ok = (np.linalg.norm(xyz[:, :2], axis=1) < BORE) & (
                abs(xyz[:, 2]) <= 0.501 * h
            )
        else:
            ok = (xyz[:, 2] >= -1.0e-9) & (xyz[:, 2] <= 1.75 * h)
        ids = np.column_stack((ix[ok] + lo, np.full(ok.sum(), d, dtype=int)))
        out.append((ids, signed[tuple(ix[ok].T)], xyz[ok]))
    return tuple(np.concatenate(parts, axis=0) for parts in zip(*out))


def routing(kind, box, mouth_z, sectors):
    """Column-stochastic map from subcell open areas to MAC boundary fluxes.

    A disk sample first seeks liquid under the bore. If unresolved, the
    sector can only enter through a nearby wet side face at the same lip.
    The support widths are numerical assumptions, not a fitted flow law.
    """
    if kind.shape != box.shape or sectors < 8 or not -7 <= mouth_z <= 7:
        raise ValueError("Unexpected port stencil")
    ix, sign, xyz = _wet_faces(kind, box, mouth_z)
    h = box.pitch
    angle = np.arange(sectors) * math.tau / sectors
    unit = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(sectors)))
    base = ix[:, 3] == 2
    fraction = np.zeros((len(ix), sectors))
    far = 0.0

    def weights(at, target, radius):
        diff = xyz[at, None, :] - target[None, :, :]
        d = np.linalg.norm(diff, axis=2)
        w = np.maximum(0.0, 1.0 - (d / radius) ** 2) ** 2
        total = w.sum(axis=0)
        w[:, total > 0] /= total[total > 0]
        return w, d, total > 0

    side, sd, reachable = weights(~base, OUTER * unit, 2 * h)
    rings = 8
    for j in range(rings):
        point = BORE * math.sqrt((j + 0.5) / rings) * unit
        bottom, bd, ok = weights(base, point, 1.1 * h)
        if not np.all(ok | reachable):
            raise ValueError("No wet tube face within the port stencil")
        fraction[base] += bottom / rings
        portion = side * (~ok)[None, :]
        fraction[~base] += portion / rings
        far = max(
            far,
            float(bd[bottom > 0].max(initial=0.0)),
            float(sd[portion > 0].max(initial=0.0)),
        )
    used = fraction.sum(1) > 0.0
    if np.abs(fraction.sum(0) - 1).max() > 1e-12:
        raise RuntimeError("Unbalanced opening quadrature")
    return PortMap(ix[used], sign[used], fraction[used], far)
