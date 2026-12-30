"""Conservative wall displacement on a local open column of liquid.

Each shared face carries a single signed volume integrated over one step.
An optional predictor supplies displacements in mm, not rates. The top
plane exchanges fluid with a reservoir. Side walls and bottom are fixed.
"""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from .wet_cells import Liquid


def _solve(A, b):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            x = spsolve(A, b)
        except MatrixRankWarning as exc:
            raise ArithmeticError("Singular moving-volume system") from exc
    if not np.isfinite(x).all():
        raise ArithmeticError("Nonfinite moving-volume solution")
    return x


def _shape(a):
    axes = a.faces_mm
    if len(axes) != 3 or any(
        f.ndim != 1 or len(f) < 2 or not np.isfinite(f).all() or np.any(np.diff(f) <= 0)
        for f in axes
    ):
        raise ValueError("Invalid grid")
    dx, dy, dz = np.ix_(*(np.diff(f) for f in axes))
    full = dx * dy * dz
    if (
        a.volume_mm3.shape != full.shape
        or not np.isfinite(a.volume_mm3).all()
        or np.any((a.volume_mm3 < 0) | (a.volume_mm3 > full + 1e-11))
    ):
        raise ValueError("Invalid liquid volume")
    for k, (area, cap) in enumerate(
        zip(a.area_mm2, (dy * dz, dx * dz, dx * dy), strict=True)
    ):
        shape = list(full.shape)
        shape[k] += 1
        if (
            area.shape != tuple(shape)
            or not np.isfinite(area).all()
            or np.any((area < 0) | (area > cap + 1e-11))
        ):
            raise ValueError("Invalid open area")
    z = a.area_mm2[2]
    if np.any(z[:, :, 0] > 1.0e-12) or np.max(abs(z[:, :, -1:] - dx * dy)) > 1.0e-11:
        raise ValueError("The surface must stay above the base and below the open top")
    return full.shape


@dataclass(frozen=True, slots=True)
class Exchange:
    old: Liquid
    new: Liquid
    flux_mm3: tuple

    @property
    def out_mm3(self):
        return float(np.maximum(0.0, self.flux_mm3[2][:, :, -1]).sum())

    @property
    def in_mm3(self):
        return float(np.maximum(0.0, -self.flux_mm3[2][:, :, -1]).sum())

    def residual_mm3(self):
        return (
            self.new.volume_mm3
            - self.old.volume_mm3
            + sum(np.diff(f, axis=k) for k, f in enumerate(self.flux_mm3))
        )


def _links(ids, axes, areas):
    # The extra vertex (count) is the unbounded top with zero potential.
    count = int(ids.max()) + 1
    for k, (axis, area) in enumerate(zip(axes, areas, strict=True)):
        near, far = np.moveaxis(ids, k, 0)[:-1], np.moveaxis(ids, k, 0)[1:]
        d = (axis[2:] - axis[:-2]) * 0.5
        face_ids = np.arange(area.size).reshape(area.shape)
        indices = np.moveaxis(face_ids, k, 0)[1:-1]
        wet = (near >= 0) & (far >= 0) & (area.ravel()[indices] > 0)
        yield (
            k,
            indices[wet],
            near[wet],
            far[wet],
            np.broadcast_to(d[:, None, None], near.shape)[wet],
        )
        if k == 2:
            top = ids[:, :, -1].ravel()
            if np.any(top < 0):
                raise ValueError("Empty top cell")
            yield (
                k,
                face_ids[:, :, -1].ravel(),
                top,
                np.full_like(top, count),
                np.full(len(top), 0.5 * (axis[-1] - axis[-2])),
            )


def project(old: Liquid, new: Liquid, *, predict_mm=None):
    """Minimize sum((d/A) (q-q*)²) with div(q) = V_old - V_new."""
    shape = _shape(old)
    if _shape(new) != shape or any(
        not np.array_equal(x, y)
        for x, y in zip(old.faces_mm, new.faces_mm, strict=True)
    ):
        raise ValueError("Cannot change the grid during a step")
    areas = tuple(
        0.5 * (x + y) for x, y in zip(old.area_mm2, new.area_mm2, strict=True)
    )
    if predict_mm is not None:
        if len(predict_mm) != 3 or any(
            v.shape != a.shape or not np.isfinite(v).all()
            for v, a in zip(predict_mm, areas, strict=True)
        ):
            raise ValueError("Predictor requires a finite displacement for each face")
    use = (old.volume_mm3 > 0) | (new.volume_mm3 > 0)
    ids = np.full(shape, -1, int)
    n = int(use.sum())
    ids[use] = np.arange(n)
    links = list(_links(ids, old.faces_mm, areas))
    left = np.concatenate([e[2] for e in links])
    right = np.concatenate([e[3] for e in links])
    edges = np.arange(len(left))
    incidence = sparse.coo_matrix(
        (np.repeat([1.0, -1.0], len(left)), (np.r_[left, right], np.tile(edges, 2))),
        shape=(n + 1, len(left)),
    ).tocsr()
    # All components need a path to a reservoir, even if unforced for now.
    if (
        sparse.csgraph.connected_components(
            incidence @ incidence.T, directed=False, return_labels=False
        )
        != 1
    ):
        raise ArithmeticError("Trapped pocket needs a separate volume constraint")
    D = incidence[:-1]
    section = np.concatenate([areas[k].ravel()[ix] for k, ix, *_ in links])
    weights = section / np.concatenate([e[4] for e in links])
    predicted = np.zeros_like(weights)
    if predict_mm is not None:
        predicted = section * np.concatenate(
            [predict_mm[k].ravel()[ix] for k, ix, *_ in links]
        )
    rhs = old.volume_mm3[use] - new.volume_mm3[use] - D @ predicted
    L = D @ sparse.diags(weights) @ D.T
    potential = _solve(L, rhs)
    q = predicted + weights * (D.T @ potential)
    flux = tuple(np.zeros_like(a) for a in areas)
    start = 0
    for k, ix, *_ in links:
        flux[k].flat[ix] = q[start : start + len(ix)]
        start += len(ix)
    return Exchange(old, new, flux)


@dataclass(frozen=True, slots=True)
class Carried:
    c: np.ndarray
    left_mm3: float
    out_mm3: float
    error_mm3: float


def carry(step: Exchange, concentration, *, inflow: float):
    """Implicit first-order upwind exchange, including vanishing cells.

    Integrate the *mass* of the old cell. Its final concentration is a
    temporary unknown even if the cell closes completely. Each inner flux
    contributes equal and opposite amounts to its two adjacent cells.
    """
    initial = np.asarray(concentration, dtype=float)
    start, end = step.old.volume_mm3, step.new.volume_mm3
    if (
        initial.shape != start.shape
        or not np.isfinite(initial).all()
        or np.any(initial < -1.0e-10)
        or np.any(initial > 1.0 + 1.0e-10)
        or not 0.0 <= inflow <= 1.0
    ):
        raise ValueError("Expected a bounded, finite volume fraction")
    active = (start > 0) | (end > 0)
    n = int(active.sum())
    ids = np.full(active.shape, -1, int)
    ids[active] = np.arange(n)
    donors = []
    receivers = []
    payload = []
    for k, flux in enumerate(step.flux_mm3):
        field = np.moveaxis(flux, k, 0)[1:-1]
        index = np.moveaxis(ids, k, 0)
        flowing = field != 0.0
        v = field[flowing]
        lo = index[:-1][flowing]
        hi = index[1:][flowing]
        if (lo < 0).any() or (hi < 0).any():
            raise ValueError("Transport into a fully closed cell")
        donors.append(np.where(v > 0, lo, hi))
        receivers.append(np.where(v > 0, hi, lo))
        payload.append(np.abs(v))
    outgoing = np.concatenate(donors)
    entering = np.concatenate(receivers)
    swept = np.concatenate(payload)
    transfer = sparse.coo_matrix((swept, (entering, outgoing)), shape=(n, n)).tocsr()
    top = step.flux_mm3[2][:, :, -1]
    vent = ids[:, :, -1]
    diagonal = end[active] + np.bincount(outgoing, swept, minlength=n)
    diagonal[vent] += np.maximum(top, 0.0)
    rhs = start[active] * initial[active]
    rhs[vent] += np.maximum(-top, 0.0) * inflow
    x = _solve(sparse.diags(diagonal) - transfer, rhs)
    c = np.zeros_like(start)
    c[active] = x
    c[end == 0.0] = 0.0
    out = float(np.sum(np.maximum(0.0, top) * c[:, :, -1]))
    left = float(np.sum(c * end))
    return Carried(
        c, left, out, left + out - float(np.sum(start * initial)) - step.in_mm3 * inflow
    )
