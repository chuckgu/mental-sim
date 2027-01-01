"""Cell-centred skin geometry. World units mm, z grows into the skin.

The centre of the upper surface is (0, 0, 0). Array axes are z,y,x.
Vessels sweep a ball along a polyline. Each point at a bifurcation has
one owner, so two branches cannot both absorb the same energy.
"""

from dataclasses import dataclass, replace
import math
from typing import Callable

import numpy as np

from .materials import THERMAL, Thermal, properties
from .photons import Optical, Transport

Spectrum = Optical | Callable[[int], Optical]


@dataclass(frozen=True)
class Layer:
    """An explicit spectrum fixes optics even after heating or evaporation."""

    name: str
    thickness_mm: float
    optical: Spectrum | None = None
    thermal: Thermal | None = None

    def __post_init__(self):
        if not self.name or not 0 < self.thickness_mm < math.inf:
            raise ValueError("Expected a named layer with a positive thickness")
        if self.name not in THERMAL and (self.optical is None or self.thermal is None):
            raise ValueError("A new layer needs both optical and thermal properties")


@dataclass(frozen=True)
class Vessel:
    """Lumen diameter. Wall thickness is added on each side."""

    points_mm: tuple[tuple[float, float, float], ...]
    diameter_mm: float
    wall_mm: float = 0.01

    def __post_init__(self):
        p = np.asarray(self.points_mm, float)
        if not (
            p.ndim == 2
            and p.shape[1] == 3
            and len(p) >= 2
            and np.isfinite(p).all()
            and (self.steps_mm > 1e-10).all()
            and 0 < self.diameter_mm < math.inf
            and 0 <= self.wall_mm < math.inf
        ):
            raise ValueError("Invalid vessel path or dimensions")

    @property
    def steps_mm(self):
        return np.linalg.norm(np.diff(self.points_mm, axis=0), axis=1)

    @property
    def length_mm(self):
        return float(self.steps_mm.sum())


@dataclass(frozen=True)
class _Tag:
    name: str
    thermal: Thermal
    optical: Spectrum | None
    region: int
    pigment: float = 0.0
    dermal_blood: float = 0.0131
    saturation: float = 0.47
    melanin_exponent: float = 4.0

    def at(self, nm, altered=False):
        if self.optical is None:
            return properties(
                self.name,
                nm,
                self.pigment,
                altered=altered,
                dermal_blood=self.dermal_blood,
                saturation=self.saturation,
                melanin_exponent=self.melanin_exponent,
            )
        return self.optical(nm) if callable(self.optical) else self.optical


def _cells(length, spacing):
    count = round(length / spacing)
    if count <= 0 or abs(count * spacing - length) > 1e-7:
        raise ValueError(f"{length} mm does not partition into cells of {spacing} mm")
    return count


def _map(field, x, y):
    data = field(x[None, :], y[:, None]) if callable(field) else field
    grid = np.broadcast_to(np.asarray(data, float), (len(y), len(x)))
    if not np.isfinite(grid).all():
        raise ValueError("A spatial input is not finite")
    return grid


STACK = (Layer("epidermis", 0.07), Layer("dermis", 1.2), Layer("fat", 0.73))


class Patch:
    """Surface fields are scalars, y,x arrays, or vectorised f(x_mm,y_mm).

    The varying epidermis takes space from the dermis or gives it back.
    Melanin is a volume fraction averaged across the local epidermis.
    A higher basal concentration redistributes this fixed column amount.
    """

    def __init__(
        self,
        size_mm=(2.0, 2.0),
        layers=STACK,
        vessels=(),
        *,
        pitch_mm=0.01,
        dz_mm=None,
        index=1.37,
        epidermis_mm=None,
        melanin=0.04,
        dermal_blood=0.0131,
        dermal_so2=0.47,
        vessel_so2=0.85,
        melanin_exponent=4.0,
        optical_depth_mm=8.0,
        basal_ratio=3.0,
        basal_mm=0.01,
        segment_mm=0.5,
        blood=None,
        wall=None,
    ):
        layers = tuple(layers)
        self.vessels = tuple(vessels)
        self.dermal_blood = dermal_blood
        self.dermal_so2 = dermal_so2
        self.vessel_so2 = vessel_so2
        self.melanin_exponent = melanin_exponent
        self.index = index
        self.extension = None
        if optical_depth_mm is not None:
            if not 0 < optical_depth_mm < math.inf:
                raise ValueError("Expected a positive optical depth")
            if (
                layers
                and layers[-1].name == "fat"
                and optical_depth_mm > sum(q.thickness_mm for q in layers) + 1e-8
            ):
                self.extension = (optical_depth_mm, len(layers) - 1)
        self.xy = pitch_mm
        self.dz = dz_mm if dz_mm is not None else pitch_mm
        if not (
            0 < self.xy < math.inf
            and 0 < self.dz < math.inf
            and 0 < segment_mm < math.inf
            and 0 < basal_ratio < math.inf
            and 1 <= index < math.inf
            and all(0 <= x <= 1 for x in (dermal_blood, dermal_so2, vessel_so2))
            and 0 < melanin_exponent < math.inf
            and layers
        ):
            raise ValueError("Invalid mesh or optics")
        names = [layer.name for layer in layers]
        if len(set(names)) != len(names):
            raise ValueError("Each layer needs a distinct name for damage readout")
        if "epidermis" in names[1:]:
            raise ValueError("The epidermis must be the surface layer")
        if self.vessels and {"blood", "wall"}.intersection(names):
            raise ValueError("Vessel regions cannot also be surface columns")
        nx, ny = (_cells(e, self.xy) for e in size_mm)
        ns = [_cells(layer.thickness_mm, self.dz) for layer in layers]
        nz = sum(ns)
        if nx * ny * nz >= 2**31:
            raise ValueError("Mesh exceeds the device index range")
        labels = np.empty((nz, ny, nx), np.uint16)
        self.tags = []
        self.segments = []
        self.layers = layers

        def xy(n):
            return (np.arange(n) + 0.5 - 0.5 * n) * self.xy

        self.x, self.y, self.z = xy(nx), xy(ny), (np.arange(nz) + 0.5) * self.dz
        k = 0
        for layer, n in zip(layers, ns):
            region = -2 if layer.name == "epidermis" else -1
            i = self._add(
                _Tag(
                    layer.name,
                    layer.thermal or THERMAL[layer.name],
                    layer.optical,
                    region,
                )
            )
            labels[k : k + n] = i
            k += n
        if layers[0].name == "epidermis":
            n = ns[0]
            if epidermis_mm is not None:
                if len(ns) < 2 or layers[1].name != "dermis":
                    raise ValueError(
                        "Varying the epidermis requires an adjacent dermis"
                    )
                depth = np.rint(_map(epidermis_mm, self.x, self.y) / self.dz).astype(
                    int
                )
                if depth.min() < 1 or depth.max() >= sum(ns[:2]):
                    raise ValueError("Empty epidermis or underlying dermis")
            else:
                depth = np.full((ny, nx), n, int)
            self.epidermis_mm = depth * self.dz
            pigment = _map(melanin, self.x, self.y)
            b = np.minimum(depth, _cells(basal_mm, self.dz))
            conc = pigment * depth / (depth + (basal_ratio - 1) * b)
            if pigment.min() < 0 or max(1.0, basal_ratio) * conc.max() > 1 + 1e-10:
                raise ValueError("Local pigment fraction outside [0,1]")
            upper, base = self._pigment(conc), self._pigment(conc * basal_ratio)
            for k in range(max(n, int(depth.max()))):
                labels[k] = np.where(k < depth - b, upper, np.where(k < depth, base, 1))
        elif epidermis_mm is not None:
            raise ValueError("No surface epidermis")
        self.labels = labels
        if self.vessels:
            self._vascularize(segment_mm, blood, wall)
        self.regions = np.array([t.region for t in self.tags], np.int32)

    def _add(self, tag):
        tag = replace(
            tag,
            dermal_blood=self.dermal_blood,
            saturation=self.vessel_so2 if tag.name == "blood" else self.dermal_so2,
            melanin_exponent=self.melanin_exponent,
        )
        if len(self.tags) >= 65535:
            raise ValueError("Too many material labels")
        self.tags.append(tag)
        return len(self.tags) - 1

    def _pigment(self, values):
        # One part in 10,000. Retain only levels present on this patch.
        layer = self.layers[0]
        levels, inverse = np.unique(
            np.rint(values * 10000).astype(int), return_inverse=True
        )
        start = len(self.tags)
        for m in levels:
            self._add(
                _Tag(
                    layer.name, self.tags[0].thermal, layer.optical, -2, float(m) * 1e-4
                )
            )
        return (start + inverse.reshape(values.shape)).astype(np.uint16)

    def _vascularize(self, segment_mm, blood, wall):
        # Store distance only down to the deepest vessel, and touch only
        # small axis-aligned boxes surrounding individual path segments.
        zmax = max(
            np.max(np.array(v.points_mm)[:, 2]) + v.diameter_mm / 2 + v.wall_mm
            for v in self.vessels
        )
        owner = np.full(
            (
                int(np.searchsorted(self.z, zmax, side="right")),
                len(self.y),
                len(self.x),
            ),
            np.inf,
            np.float32,
        )
        # The nearest lumen owns the wall at a bifurcation. Keep the
        # angular code with that decision, including when a later lumen
        # replaces a previously selected wall. Zero denotes no wall.
        angle = np.zeros(owner.shape, np.uint8)
        for idx, vein in enumerate(self.vessels):
            path = np.asarray(vein.points_mm, float)
            n = max(1, int(math.ceil(vein.length_mm / segment_mm - 1e-9)))
            length = vein.length_mm / n
            first = len(self.tags)
            for j in range(n):
                region = len(self.segments)
                self.segments.append((idx, j * length, (j + 1) * length))
                self._add(_Tag("blood", THERMAL["blood"], blood, region))
                self._add(_Tag("wall", THERMAL["wall"], wall, region))
            a = 0.0
            outer = vein.diameter_mm / 2 + vein.wall_mm
            for p, q, ds in zip(path, path[1:], vein.steps_mm):
                bounds = []
                for axis, lo, hi in zip(
                    (self.x, self.y, self.z), np.minimum(p, q), np.maximum(p, q)
                ):
                    bounds.append(
                        slice(
                            np.searchsorted(axis, lo - outer),
                            np.searchsorted(axis, hi + outer, side="right"),
                        )
                    )
                i, j, k = bounds
                dx = self.x[None, None, i] - p[0]
                dy = self.y[None, j, None] - p[1]
                dz = self.z[k, None, None] - p[2]
                u = (q - p) / ds
                t = np.clip(dx * u[0] + dy * u[1] + dz * u[2], 0, ds)
                d = (
                    np.sqrt(
                        (dx - u[0] * t) ** 2
                        + (dy - u[1] * t) ** 2
                        + (dz - u[2] * t) ** 2
                    )
                    - vein.diameter_mm / 2
                )
                old = owner[k, j, i]
                use = (d <= vein.wall_mm) & (d < old)
                if use.any():
                    if hasattr(self, "epidermis_mm") and np.any(
                        use & (self.z[k, None, None] < self.epidermis_mm[None, j, i])
                    ):
                        raise ValueError("Vessel intersects the epidermis")
                    old[use] = d[use]
                    seg = np.minimum(((a + t[use]) / length).astype(int), n - 1)
                    self.labels[k, j, i][use] = first + 2 * seg + (d[use] > 0)
                    angular = angle[k, j, i]
                    angular[use] = 0
                    # Project the direction to the skin (-z) onto the
                    # local cross-section. Use +x for an axial segment.
                    face = u * u[2]
                    face[2] -= 1.0
                    if np.linalg.norm(face) < 1.0e-10:
                        face = np.array([1.0, 0.0, 0.0])
                    face /= np.linalg.norm(face)
                    side = np.cross(u, face)
                    wz, wy, wx = np.nonzero(use & (d > 0))
                    vx = dx.ravel()[wx]
                    vy = dy.ravel()[wy]
                    vz = dz.ravel()[wz]

                    def dot(axis):
                        return vx * axis[0] + vy * axis[1] + vz * axis[2]

                    # Centre sector zero on the superficial face.
                    phi = np.arctan2(dot(side), dot(face))
                    angular[wz, wy, wx] = 1 + (
                        np.floor(phi * (4 / np.pi) + 0.5).astype(int) % 8
                    )
                a += ds
        # Keep final ownership at branches. Exchanging a few lumen segments
        # should not require scanning the entire optical volume every time.
        self.blood_index = np.flatnonzero(owner <= 0).astype(np.int32)
        self.wall_index = np.flatnonzero(angle).astype(np.int32)
        ids = self.labels.ravel()[self.wall_index]
        segments = np.array([t.region for t in self.tags], np.int32)[ids]
        self.wall_bin = segments * 8 + (angle.ravel()[self.wall_index] - 1)
        self.wall_counts = np.bincount(
            self.wall_bin, minlength=8 * len(self.segments)
        ).reshape(-1, 8)

    @property
    def length_mm(self):
        return sum(v.length_mm for v in self.vessels)

    def medium(self, nm, *, device="cuda:0", aggregate_xy=1, counts_z=None):
        return Transport(
            self.labels,
            (self.xy, self.xy, self.dz),
            [m.at(nm) for m in self.tags],
            index=self.index,
            regions=self.regions,
            extension=self.extension,
            device=device,
            aggregate_xy=aggregate_xy,
            counts_z=counts_z,
        )
