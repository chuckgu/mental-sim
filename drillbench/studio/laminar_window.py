"""Geometry of a burr sweep through the labelled posterior arch of one vertebra.

All coordinates are millimetres. u is transverse, v points cranially along
the slot, w points out of the bone along the assumed tool axis. A pair of
heights denotes a single solid interval, never a sum of disjoint segments.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

TOOL_RADIUS = 1.65
TRAVEL_MM = 3.0


class RangeError(ValueError):
    """No complete two-sided sheet at the prescribed site."""


def _unit(v):
    return v / np.linalg.norm(v)


def axis_frame(side):
    """One mirrored, oblique approach relative to local right, superior, posterior."""
    if side not in (-1, 1):
        raise ValueError("Expected anatomical left (-1) or right (1)")
    normal = _unit(np.array([0.50 * side, 0.25, 1.0]))
    transverse = _unit(np.cross([0.0, 1.0, 0.0], normal))
    return np.stack([transverse, np.cross(normal, transverse), normal], axis=1)


def disk(u, v):
    """Capsule, including both round ends of the swept ball."""
    return (
        u * u + np.maximum(np.abs(v) - TRAVEL_MM / 2, 0) ** 2
        <= TOOL_RADIUS**2 + 1.0e-12
    )


@dataclass(frozen=True)
class Envelope:
    outer: np.ndarray
    inner: np.ndarray
    pitch: float

    def __post_init__(self):
        if (
            self.outer.ndim != 2
            or self.outer.shape != self.inner.shape
            or any(s % 2 != 1 for s in self.inner.shape)
            or not (0 < self.pitch <= 0.5)
        ):
            raise ValueError("Need two centred grids of equal odd dimensions")

    def coordinates(self):
        return np.meshgrid(
            *[(np.arange(n) - n // 2) * self.pitch for n in self.outer.shape],
            indexing="ij",
        )

    def at(self, u, v):
        """Interpolate the two surfaces. No extrapolation outside the patch."""
        p, q = np.broadcast_arrays(u, v)
        i, j = np.array(self.outer.shape) // 2
        coords = np.array([p.ravel() / self.pitch + i, q.ravel() / self.pitch + j])
        return tuple(
            ndi.map_coordinates(
                f, coords, order=1, output=np.float64, cval=np.nan
            ).reshape(p.shape)
            for f in (self.outer, self.inner)
        )

    def pack(self):
        """Retain the original 0.2 mm knots. Micrometres are storage units only."""
        if self.pitch != 0.05 or self.outer.shape != (201, 261):
            raise ValueError("Not a projected 0.05 mm envelope")
        a, b = (data[::4, 2:-2:4] for data in (self.outer, self.inner))
        valid = np.isfinite(a) & np.isfinite(b) & (a > b)

        def serialize(field):
            return [
                [
                    int(round(z * 1000)) if keep else None
                    for z, keep in zip(line, mask, strict=True)
                ]
                for line, mask in zip(field, valid, strict=True)
            ]

        return dict(pitch_mm=0.2, outer_um=serialize(a), inner_um=serialize(b))

    @classmethod
    def unpack(cls, data):
        a, b = (
            np.asarray(data[k + "_um"], dtype=float) * 0.001 for k in ("outer", "inner")
        )
        if (
            data["pitch_mm"] != 0.2
            or a.shape != (51, 65)
            or b.shape != a.shape
            or np.any(np.isnan(a) != np.isnan(b))
            or np.isinf(a).any()
            or np.isinf(b).any()
            or np.any(a <= b)
        ):
            raise ValueError("Invalid paired height fields")
        return cls(a, b, 0.2)

    def window(self, *, rectangle=False):
        u, v = self.coordinates()
        if (
            u.max() + 1.0e-8 < TOOL_RADIUS
            or v.max() + 1.0e-8 < TOOL_RADIUS + TRAVEL_MM / 2
        ):
            raise RangeError("incomplete_extent")
        if rectangle:
            return (np.abs(u) <= TOOL_RADIUS + 1.0e-12) & (
                np.abs(v) <= TOOL_RADIUS + TRAVEL_MM / 2 + 1.0e-12
            )
        return disk(u, v)


def _inclination(n):
    return float(np.rad2deg(np.arctan2(np.linalg.norm(n[:2]), n[2])))


def metrics(sheet, *, rectangle=False):
    """Absolute tilt from the tool and angle between two least-squares planes."""
    u, v = sheet.coordinates()
    keep = sheet.window(rectangle=rectangle)
    a, b = sheet.outer[keep], sheet.inner[keep]
    t = a - b
    if not np.isfinite(t).all() or t.min() <= 0:
        raise RangeError("missing_chord")
    design = np.column_stack((u[keep], v[keep], np.ones(t.size)))
    planes = np.linalg.lstsq(design, np.column_stack((a, b)), rcond=None)[0]
    na, nb = (_unit(np.r_[-p[:2], 1.0]) for p in planes.T)
    angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(na, nb)), na @ nb))
    return dict(
        center_mm=float(t[t.size // 2]),
        median_mm=float(np.median(t)),
        min_mm=float(t.min()),
        max_mm=float(t.max()),
        range_mm=float(np.ptp(t)),
        outer_deg=_inclination(na),
        inner_deg=_inclination(nb),
        between_deg=float(angle),
        outer_span_mm=float(np.ptp(a)),
        inner_span_mm=float(np.ptp(b)),
        outer_slope=planes[:2, 0].tolist(),
        inner_slope=planes[:2, 1].tolist(),
    )


def _half_voxel(to_tool, step):
    """Rasterize the upper envelope of the native half-voxel ball in tool space.

    For each offset in (u,v) solve ||A^-1 @ [u,v,w]||^2 <= 1/4 for w.
    Lower envelope follows from central symmetry, including oblique affines.
    """
    inv = np.linalg.inv(to_tool)
    g = inv.T @ inv
    radii = np.ceil(0.5 * np.linalg.norm(to_tool[:2], axis=1) / step).astype(int)
    i, j = np.mgrid[-radii[0] : radii[0] + 1, -radii[1] : radii[1] + 1]
    x, y = i * step, j * step
    a = g[2, 2]
    b = g[0, 2] * x + g[1, 2] * y
    c = g[0, 0] * x * x + 2 * g[0, 1] * x * y + g[1, 1] * y * y - 0.25
    det = b * b - a * c
    keep = det >= -1.0e-12
    return i[keep], j[keep], (np.sqrt(np.maximum(det[keep], 0)) - b[keep]) / a


def _offsets(sheet, to_tool, rectangle):
    """Dilate and erode the slab at the fixed rays, retaining losses at free edges."""
    use = sheet.window(rectangle=rectangle)
    x, y = np.nonzero(use)
    i, j, z = _half_voxel(to_tool, sheet.pitch)
    if x.min() < i.max() or y.min() < j.max():
        raise RangeError("insufficient_margin")
    w = use.shape[1]
    indices = x * w + y
    steps = i * w + j
    valid = (
        np.isfinite(sheet.outer)
        & np.isfinite(sheet.inner)
        & (sheet.outer > sheet.inner)
    )

    def change(field, missing):
        flat = np.where(valid, field, missing).ravel()
        out = np.full_like(field, np.nan, dtype=float)
        inn = out.copy()
        # Only the selected window is queried. Bound the working set on anisotropic CTs.
        for begin in range(0, indices.size, 512):
            p = indices[begin : begin + 512]
            out.flat[p] = np.max(flat[p[:, None] - steps] + z, axis=1)
            inn.flat[p] = np.min(flat[p[:, None] + steps] - z, axis=1)
        return out, inn

    top, low_top = change(sheet.outer, -np.inf)
    # Swap max and min on the inner face. Reflecting w alone would also
    # require reflecting the mixed terms in the native voxel metric.
    high_bottom, bottom = change(sheet.inner, np.inf)
    return Envelope(top, bottom, sheet.pitch), Envelope(
        low_top, high_bottom, sheet.pitch
    )


def uncertainty(sheet, to_tool, *, rectangle=False):
    """Two coherent offsets and a conservative interval with local signs free.

    An edge lost on erosion cannot support a lower bound on thickness range.
    No distribution or independence of segmentation errors is assumed.
    """
    nominal = metrics(sheet, rectangle=rectangle)
    out, inn = _offsets(sheet, np.asarray(to_tool), rectangle)
    larger = metrics(out, rectangle=rectangle)
    try:
        smaller = metrics(inn, rectangle=rectangle)
    except RangeError:
        return dict(
            outward=larger,
            inward=None,
            bias_range_mm=None,
            min_range_mm=None,
            max_range_mm=None,
            bias_inner_span_mm=None,
            min_inner_span_mm=None,
            max_inner_span_mm=None,
        )

    def difference(key):
        return max(abs(x[key] - nominal[key]) for x in (larger, smaller))

    # Thickening displaces the inner (canal) face toward negative w.
    # A sloping plate can be of constant thickness but still emerge early.
    keep = sheet.window(rectangle=rectangle)
    low = out.inner[keep]
    high = inn.inner[keep]
    return dict(
        outward=larger,
        inward=smaller,
        bias_inner_span_mm=difference("inner_span_mm"),
        min_inner_span_mm=max(0.0, float(low.max() - high.min())),
        max_inner_span_mm=float(high.max() - low.min()),
        bias_range_mm=difference("range_mm"),
        min_range_mm=max(0.0, smaller["max_mm"] - larger["min_mm"]),
        max_range_mm=larger["max_mm"] - smaller["min_mm"],
    )


def axial_section(field, z):
    """First continuous piece seen from +w and the gap beyond it.

    Linear interpolation at occupancy 1/2. Never join two chords through air.
    """
    if (
        field.ndim != 3
        or field.shape[-1] != len(z)
        or len(z) < 3
        or not np.all(np.diff(z) > 0)
    ):
        raise ValueError("Need increasing samples along the third axis")
    samples = field.reshape(-1, len(z))
    solid = samples >= 0.5
    # From the back of the scan, locate exit/entry/exit in that order.
    face = solid[:, :-1] & ~solid[:, 1:]
    back = ~solid[:, :-1] & solid[:, 1:]
    ifrom = len(z) - 2
    end = ifrom - np.argmax(face[:, ::-1], axis=1)
    begin = ifrom - np.argmax(back[:, ::-1], axis=1)
    valid = ~solid[:, -1] & face.any(1) & back.any(1) & (end > begin)
    face[np.arange(len(samples)), end] = False
    next_end = ifrom - np.argmax(face[:, ::-1], axis=1)

    def at(i):
        a = samples[np.arange(len(samples)), i].astype(float)
        b = samples[np.arange(len(samples)), i + 1].astype(float)
        f = np.divide(0.5 - a, b - a, where=a != b, out=np.zeros_like(a))
        return z[i] + f * (z[i + 1] - z[i])

    upper = at(end)
    lower = at(begin)
    gap = lower - np.where(face.any(1), at(next_end), z[0])
    return tuple(
        np.where(valid, f, np.nan).reshape(field.shape[:2]) for f in (upper, lower, gap)
    )


@dataclass(frozen=True)
class Frame:
    # centre in native voxels, anatomical directions in patient RSP, voxel -> RSP
    center: np.ndarray
    axes: np.ndarray
    basis: np.ndarray
    asymmetry: float


@dataclass(frozen=True)
class Site:
    side: int
    origin: np.ndarray
    low: float
    high: float
    edge: float


@dataclass(frozen=True)
class Projection:
    sheet: Envelope
    min_gap: float
    obstructed_fraction: float
    to_tool: np.ndarray


def _vertical(sample):
    # Estimate superior via the mid-heights of the central vertebral body,
    # avoiding posterior elements and the anterior rim. All probes in mm.
    r, s, p = np.eye(3)
    uu, vv = np.mgrid[-10:11:2.0, -18:-3:2.0]
    a = np.column_stack((uu.ravel(), vv.ravel(), np.ones(uu.size)))
    t = np.arange(-28, 28.01, 0.5)
    for _ in range(3):
        origins = a[:, :2] @ np.stack((r, p))
        inside = sample(origins[:, None, :] + t[None, :, None] * s) >= 0.5
        keep = (inside.sum(axis=1) > 26) & ~inside[:, 0] & ~inside[:, -1]
        mid = (t[inside.argmax(1)] + t[-1 - inside[:, ::-1].argmax(1)]) * 0.5
        for _ in range(4):
            if keep.sum() < 16:
                raise RangeError("body_incomplete")
            k, _, rank, _ = np.linalg.lstsq(a[keep], mid[keep], rcond=None)
            if rank < 3:
                raise RangeError("body_incomplete")
            keep &= abs(a @ k - mid) < 1.8
        s = _unit(s - r * k[0] - p * k[1])
        p = _unit(np.cross(r, s))
        r = _unit(np.cross(s, p))
    return r, s, p


def local_frame(labels, level, basis):
    """Estimate the local vertebral axes without a site, cut or case-specific hint."""
    from scipy.optimize import minimize

    label = labels == level
    loc = np.argwhere(label)
    if not len(loc):
        raise RangeError("level_absent")
    if np.any(loc.min(0) == 0) or np.any(loc.max(0) == np.asarray(labels.shape) - 1):
        raise RangeError("level_clipped")
    center = loc.mean(0)
    inv = np.linalg.inv(basis)

    def lookup(field, phys):
        ijk = phys @ inv.T + center
        return ndi.map_coordinates(field, np.moveaxis(ijk, -1, 0), order=1)

    # Crop before filtering so no full-volume floating-point copy is needed.
    lo = np.maximum(loc.min(0) - 6, 0)
    sub = tuple(slice(i, j) for i, j in zip(lo, loc.max(0) + 7, strict=True))
    body = label[sub].astype("f")
    center -= lo
    r, s, p = _vertical(lambda x: lookup(body, x))
    # Maximise reflected occupancy. Keep the whole posterior arch in the fit.
    points = (loc - lo - center) @ basis.T
    points = points[np.abs(points @ r) < 33]
    dorsal = points @ p
    sm = ndi.gaussian_filter(body, 1.0 / np.linalg.norm(basis, axis=0), mode="constant")
    weight = np.where(dorsal > 7, 2.5, 1.0)

    def normal(theta):
        a = np.deg2rad(theta)
        return np.cos(a) * r + np.sin(a) * p

    def mismatch(param):
        offset, ang = param
        n = normal(ang)
        reflected = points - 2 * (points @ n - offset)[:, None] * n
        return float(1.0 - np.average(lookup(sm, reflected), weights=weight))

    result = minimize(
        mismatch,
        [0.0, 0.0],
        method="Powell",
        bounds=[(-7, 7), (-18, 18)],
        options=dict(xtol=0.01, ftol=1.0e-5, maxiter=20),
    )
    if not result.success:
        raise RangeError("symmetry_unresolved")
    offset, degree = result.x
    rr = normal(degree)
    axes = np.stack((rr, s, np.cross(rr, s)), axis=1)
    return Frame(center + lo + inv @ (offset * rr), axes, basis, float(result.fun))


def _image(labels, level, frame, origin, axes, spacing, start, stop, *, other=False):
    """Render in physical millimetres with a fixed 0.65 mm Gaussian bandwidth."""
    stride = np.linalg.solve(frame.basis, frame.axes @ axes)
    first = (
        frame.center
        + np.linalg.solve(frame.basis, frame.axes @ origin)
        + stride @ start
    )
    shape = tuple(np.rint((np.asarray(stop) - start) / spacing).astype(int) + 1)
    target = (labels != 0) & (labels != level) if other else labels == level
    f = ndi.affine_transform(
        target.view(np.uint8),
        stride * spacing,
        offset=first,
        output=np.float32,
        output_shape=shape,
        order=1,
        prefilter=False,
    )
    if not other:
        ndi.gaussian_filter(f, 0.65 / spacing, output=f, mode="constant")
    return f


def scout_volume(labels, level, frame):
    """Coarse scout in local RSP, independent of the subsequent sweep."""
    low = np.array([-16.0, -36.0, -8.0])
    high = np.array([16.0, 26.0, 76.0])
    axes = [np.arange(lo, hi + 0.01, 0.5) for lo, hi in zip(low, high, strict=True)]
    image = _image(labels, level, frame, np.zeros(3), np.eye(3), 0.5, low, high)
    return axes, image


def posterior(labels, level, frame):
    axes, image = scout_volume(labels, level, frame)
    out, inner, _ = axial_section(image, axes[2])
    return axes[0], axes[1], out, inner


def landmark(roof, side):
    """Lower third of the projected arch, just lateral to the spinous process."""
    x, y, outer, inner = roof
    across = side * x
    arch = (inner >= 5.0) & (outer >= 12.0) & (outer - inner >= 1.0)
    zone = (across >= 0) & (across <= 7.5)
    rows = arch[zone, :].mean(0) >= 0.85
    runs = np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2)
    if not len(runs):
        raise RangeError("arch_absent")
    a, b = runs[(runs[:, 1] - runs[:, 0]).argmax()]
    lo, hi = y[a], y[b - 1]
    if hi - lo < 2 * TOOL_RADIUS + TRAVEL_MM:
        raise RangeError("arch_short")
    aim = lo + max((hi - lo) / 3, TOOL_RADIUS + TRAVEL_MM / 2)
    # Half-prominence of the spinous process, not the thickest or flattest
    # part of a candidate window. The crossing is taken on the requested side.
    edges = []
    for j in np.flatnonzero(abs(y - aim) <= 3.0):
        valid = np.isfinite(outer[:, j])
        lateral = np.argmin(abs(across - 9))
        if not valid[lateral] or not np.any(valid & (abs(x) <= 3.0)):
            continue
        v = ndi.gaussian_filter1d(np.where(valid, outer[:, j], 0.0), 1.0)
        mid = np.argmax(np.where(abs(x) <= 3.0, v, -np.inf))
        if v[mid] < v[lateral] + 4:
            continue
        above = (v[mid] + v[lateral]) * 0.5
        edge = across[(across > across[mid]) & (v < above)]
        if len(edge):
            edges.append(float(edge.min() - 0.25))
    if len(edges) < 3:
        raise RangeError("ridge_absent")
    lateral = float(np.median(edges))
    anchor = side * max(5.5, lateral + 2.75)
    patch = (np.abs(x - anchor)[:, None] <= 0.75) & (np.abs(y - aim)[None, :] <= 1.0)
    valid = patch & arch
    if valid.sum() < patch.sum() * 0.75:
        raise RangeError("anchor_missing")
    depth = float(np.median((outer[valid] + inner[valid]) * 0.5))
    return Site(side, np.array([anchor, aim, depth]), float(lo), float(hi), lateral)


def extract(labels, level, frame, site, *, resolution=0.2):
    """Project along the tool, keeping margin for the half-voxel probe.

    Resolution is the quadrature step, not a claim of subvoxel CT information.
    """
    axes = axis_frame(site.side)
    lo = np.array([-8.0, -9.0, -26.0])
    hi = np.array([8.0, 9.0, 48.0])
    if resolution not in (0.1, 0.2, 0.25):
        raise ValueError("Unsupported geometry quadrature")
    image = _image(labels, level, frame, site.origin, axes, resolution, lo, hi)
    z = lo[2] + np.arange(image.shape[2]) * resolution
    outside, inside, gap = axial_section(image, z)
    del image
    # Refine the heights, not the input data. This gives an exact 1.65 mm
    # radius and a 0.05 mm transverse lattice for anisotropic offsets.
    offsets = np.mgrid[-100:101, -130:131] * 0.05
    uv = (offsets - lo[:2, None, None]) / resolution

    def interpolate(data):
        return ndi.map_coordinates(data, uv, order=1)

    sheet = Envelope(interpolate(outside), interpolate(inside), 0.05)
    mask = sheet.window()
    if not np.isfinite(sheet.outer[mask]).all():
        raise RangeError("missing_chord")
    clearance = interpolate(gap)[mask]
    if not np.isfinite(clearance).all():
        raise RangeError("unknown_gap")
    # A different bone in front blocks the approach. Never merge it into the sheet.
    other = _image(
        labels, level, frame, site.origin, axes, resolution, lo, hi, other=True
    )
    other_top = np.where(
        np.any(other >= 0.5, axis=2),
        z[-1 - np.argmax(other[:, :, ::-1] >= 0.5, axis=2)],
        -np.inf,
    )
    shadow = ndi.map_coordinates(other_top, uv, order=0)[mask] > sheet.outer[mask]
    return Projection(
        sheet,
        float(clearance.min()),
        float(shadow.mean()),
        axes.T @ frame.axes.T @ frame.basis,
    )
