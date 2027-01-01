"""Two-way, conservative local refinement during rapid heating.

The volume under the vessels is solved on the optical mesh. Each exterior
control volume exchanges heat with all finer faces that touch it. Covered
parent cells are scratch space during these steps. Before subsequent slow
cooling they receive the sensible and latent energy of their children, never an
extra copy of the photon energy. All histories live at the finer resolution.
"""

import math
import numpy as np
from ..engine import wp
from .heat import Heat, Mesh, INSULATED, Junction, Phase
from .region import combined

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _collapse(
    nx: int,
    ny: int,
    origin: wp.vec3i,
    cells: wp.vec3i,
    factor: int,
    starts: wp.array(dtype=int),
    fine: wp.array(dtype=float),
    links: wp.array(dtype=wp.vec4),
    local_phase: Phase,
    parent_phase: Phase,
    temp: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    x = i % cells[0]
    y = (i / cells[0]) % cells[1]
    z = i / (cells[0] * cells[1])
    j = ((z + origin[2]) * ny + y + origin[1]) * nx + x + origin[0]
    energy = float(0.0)
    latent = float(0.0)
    capacity = float(0.0)
    for k in range(starts[z], starts[z + 1]):
        for b in range(factor):
            for a in range(factor):
                sub = (
                    ((k * cells[1] + y) * factor + b) * (cells[0] * factor)
                    + x * factor
                    + a
                )
                c = 1.0 / links[sub][3]
                energy += fine[sub] * c
                if fine[sub] >= local_phase.limit:
                    latent += local_phase.vapor[sub][0] * c
                capacity += c
    t = energy / capacity
    temp[j] = t
    # The parent is a ledger only while any child is at saturation.
    # The permanent phase history stays with the child.
    if parent_phase.vapor.shape[0] > 0:
        parent_phase.vapor[j] = wp.vec2(latent / capacity, 0.0)
    # History hereafter measures only changes while the nest sleeps.
    history[j] = wp.vec4(t, t, 0.0, 0.0)


@wp.kernel
def _lift(
    nx: int,
    ny: int,
    origin: wp.vec3i,
    width: int,
    height: int,
    factor: int,
    parent: wp.array(dtype=int),
    temp: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
    fine: wp.array(dtype=float),
    record: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    x = (i % width) / factor + origin[0]
    y = ((i / width) % height) / factor + origin[1]
    z = parent[i / (width * height)] + origin[2]
    j = (z * ny + y) * nx + x
    t = temp[j]
    fine[i] = t
    record[i] = combined(record[i], history[j])


@wp.kernel
def _clear(
    nx: int,
    ny: int,
    origin: wp.vec3i,
    cells: wp.vec3i,
    temp: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    x = i % cells[0] + origin[0]
    y = (i / cells[0]) % cells[1] + origin[1]
    z = i / (cells[0] * cells[1]) + origin[2]
    j = (z * ny + y) * nx + x
    history[j] = wp.vec4(temp[j], temp[j], 0.0, 0.0)


def _edges(heat, links, i, j, g, *, interior=False):
    """Group face contributions by receiver for order-independent steps."""
    order = np.argsort(i, kind="stable")
    count = np.bincount(i, minlength=heat.size).astype(np.int32)
    start = np.zeros(heat.size + 1, np.int32)
    np.cumsum(count, out=start[1:])
    touched = np.flatnonzero(count)
    links = links.reshape(-1, 4)
    # Sign bit flags junction cells, avoiding an extra global read elsewhere.
    links[touched, 3] *= -1.0
    edge = Junction()
    edge.row = wp.array(start, dtype=int, device=heat.device)
    edge.col = wp.array(j[order], dtype=int, device=heat.device)
    edge.g = wp.array(g[order], dtype=float, device=heat.device)
    if interior and heat.size > 65536:
        # Estimate only which stencil to cache. Every incoming and outgoing
        # conductance and the signed inverse capacity must match exactly.
        sample, frequencies = np.unique(
            links[:: max(1, heat.size // 4096)], axis=0, return_counts=True
        )
        bulk = sample[frequencies.argmax()]
        regular = (links[:, 3] == bulk[3]) & (bulk[3] > 0)
        for axis, stride in enumerate((1, heat.mesh.shape[2], heat.nxy)):
            same = links[:, axis] == bulk[axis]
            regular &= same
            regular[stride:] &= same[:-stride]
        edge.uniform = wp.array(
            regular.astype(np.uint8), dtype=wp.uint8, device=heat.device
        )
        edge.common = wp.vec4(*bulk)
    # Use the physical stencil after removing old links on the interface.
    # The interior has a coarse neighbour above it, no external film.
    loss = links[:, :3].sum(axis=1)
    for t, step in enumerate((1, heat.mesh.shape[2], heat.nxy)):
        loss[step:] += links[:-step, t]
    loss += np.bincount(i, weights=g, minlength=heat.size)
    if not interior:
        mesh = heat.mesh
        loss[: heat.nxy] += 2e-3 * mesh.pitch_mm**2 * mesh.k[0].ravel() / mesh.dz_mm[0]
    dt = 0.94 / float(np.max(loss * np.abs(links[:, 3])))
    return (wp.array(links, dtype=wp.vec4, device=heat.device), edge), dt


def _join(heat, fine, offset, parents):
    """Area of each subface divided by both half-thickness resistances."""
    outside = heat.material.numpy().copy().reshape(-1, 4)
    shape = heat.mesh.shape
    inner = fine.mesh.shape
    tables = []
    for axis in range(3):
        for sign in (-1, 1):
            last = 0 if sign == -1 else inner[axis] - 1
            neighbor = parents[axis][last] + offset[axis] + sign
            if neighbor < 0 or neighbor >= shape[axis]:
                continue
            # The two indices tangent to the face run over all subfaces.
            face = [np.arange(n) for n in inner]
            face[axis] = np.array([last])
            a = np.ix_(*face)
            idx = [offset[k] + parents[k][q] for k, q in enumerate(a)]
            idx[axis] = np.full_like(a[axis], neighbor)
            b = tuple(idx)
            small = np.ravel_multi_index(a, inner)
            big = np.ravel_multi_index(b, shape)
            before = big if sign == -1 else big - (heat.nxy, shape[2], 1)[axis]
            outside[before, 2 - axis] = 0.0
            area = fine.mesh.pitch_mm * (
                fine.mesh.dz_mm[a[0]] if axis else fine.mesh.pitch_mm
            )
            half1 = (
                fine.mesh.pitch_mm if axis else fine.mesh.dz_mm[a[0]]
            ) / fine.mesh.k[a]
            half2 = (
                heat.mesh.pitch_mm if axis else heat.mesh.dz_mm[b[0]]
            ) / heat.mesh.k[b]
            g = 2.0e-3 * area / (half1 + half2)
            tables.append((big.ravel(), small.ravel(), g.ravel()))
    i, j, g = (
        np.concatenate(v).astype(dtype)
        for v, dtype in zip(zip(*tables), (np.int32, np.int32, np.float32))
    )
    exterior, dt1 = _edges(heat, outside, i, j, g)
    interior, dt2 = _edges(fine, fine.material.numpy().copy(), j, i, g, interior=True)
    return exterior, interior, min(dt1, dt2, heat.dt)


def _bounds(patch, factor, counts, margin):
    paths = [
        (np.asarray(v.points_mm), v.diameter_mm * 0.5 + v.wall_mm + margin)
        for v in patch.vessels
    ]
    lo = np.min([p.min(axis=0) - r for p, r in paths], axis=0)
    hi = np.max([p.max(axis=0) + r for p, r in paths], axis=0)
    # Boundaries are chosen in the parent grid, always below the surface.
    borders = [np.r_[0, np.cumsum(counts)]]
    borders.extend(np.arange(0, n + 1, factor) for n in patch.labels.shape[1:])
    window = []
    for i, (coord, edges) in enumerate(zip((patch.z, patch.y, patch.x), borders)):
        low, high = np.searchsorted(coord, [lo[2 - i], hi[2 - i]])
        start = max(int(i == 0), np.searchsorted(edges, low, side="right") - 1)
        end = min(len(edges) - 1, np.searchsorted(edges, high))
        if end <= start:
            return None
        window.append(edges[start : end + 1])
    return window


class Nest:
    @classmethod
    def make(cls, heat, patch, factor, counts, margin=0.05):
        if not patch.vessels or margin is None:
            return None
        bounds = _bounds(patch, factor, counts, margin)
        if not bounds or (factor == 1 and (np.diff(bounds[0]) == 1).all()):
            return None
        return cls(heat, patch, factor, counts, bounds)

    def __init__(self, heat, patch, factor, counts, bounds):
        self.base = heat
        self.factor = factor
        dev = heat.device
        initial = heat.initial_c
        origin = [int(edges[0]) for edges in bounds]
        offset = [
            np.searchsorted(np.r_[0, np.cumsum(counts)], origin[0]),
            origin[1] // factor,
            origin[2] // factor,
        ]
        starts = [np.asarray(edges - edges[0], np.int32) for edges in bounds]
        cells = [len(edges) - 1 for edges in starts]
        parents = [
            np.repeat(np.arange(m, dtype=np.int32), np.diff(edges))
            for m, edges in zip(cells, starts)
        ]
        labels = patch.labels[tuple(slice(c[0], c[-1]) for c in bounds)]

        def values(key):
            return np.array([getattr(t.thermal, key) for t in patch.tags], np.float32)[
                labels
            ]

        mesh = Mesh(
            values("k"),
            values("capacity"),
            patch.xy,
            np.full(labels.shape[0], patch.dz),
            values("water_kg_m3"),
        )
        self.fine = Heat(
            mesh,
            device=dev,
            laws=heat.laws,
            initial_c=initial,
            boiling_c=heat.boiling_c,
        )
        self.exterior, self.interior, self.dt = _join(heat, self.fine, offset, parents)
        self.dims = (mesh.shape[2], self.fine.nxy, self.fine.size)
        self.top = self.fine.boundary(INSULATED)
        self.window = tuple(origin[::-1]), tuple(labels.shape[::-1])
        self.count = math.prod(cells)
        self.geometry = (
            heat.mesh.shape[2],
            heat.mesh.shape[1],
            wp.vec3i(*offset[::-1]),
        )
        self.cells = wp.vec3i(*cells[::-1])
        self.starts = wp.array(starts[0], dtype=int, device=dev)
        self.parent = wp.array(parents[0], dtype=int, device=dev)

    def restrict(self):
        """Expose exact block energy to the next coarse step."""
        h, f = self.base, self.fine
        wp.launch(
            _collapse,
            dim=self.count,
            inputs=[
                *self.geometry,
                self.cells,
                self.factor,
                self.starts,
                f.t,
                f.material,
                f.phase,
                h.phase,
                h.t,
                h.history,
            ],
            device=h.device,
            record_tape=False,
        )

    def update(self):
        """Lift an interval evolved on the parent grid, including dose."""
        h, f = self.base, self.fine
        wp.launch(
            _lift,
            dim=f.size,
            inputs=[
                *self.geometry,
                *f.mesh.shape[2:0:-1],
                self.factor,
                self.parent,
                h.t,
                h.history,
                f.t,
                f.history,
            ],
            device=h.device,
            record_tape=False,
        )
        wp.launch(
            _clear,
            dim=self.count,
            inputs=[*self.geometry, self.cells, h.t, h.history],
            device=h.device,
            record_tape=False,
        )
