"""Instantaneous lumen exchange. No occlusion decision or perfusion clock.

Most runs resolve the blood in the fine vessel box. Even in a run with
refinement disabled, a temperature shared by several materials cannot
serve as their common *history* after one is replaced. Keep constituent
histories only for those mixed parents; conduction still has one unknown
per original control volume.
"""

import math
import numpy as np

from ..engine import wp
from .heat import Phase
from .region import combined

wp.set_module_options({"enable_backward": False})


@wp.struct
class Components:
    # Unallocated in the usual fine and nested runs.
    start: wp.array(dtype=int)
    z0: wp.array(dtype=int)
    factor: int
    nx: int
    plane: int
    pending: int
    t: wp.array(dtype=float)
    history: wp.array(dtype=wp.vec4)
    vapor: wp.array(dtype=wp.vec2)


@wp.func
def slot(m: Components, parent: int, optical: int):
    if m.start.shape[0] > 0:
        first = m.start[parent]
        if first >= 0:
            z = optical / m.plane
            dz = z - m.z0[z]
            dy = ((optical % m.plane) / m.nx) % m.factor
            return first + (dz * m.factor + dy) * m.factor + (optical % m.nx) % m.factor
    return -1


@wp.func
def past(m: Components, i: int, record: wp.vec4):
    if m.pending != 0:
        return combined(m.history[i], record)
    return m.history[i]


@wp.func
def steam(m: Components, i: int, value: wp.vec2):
    if m.pending != 0:
        return wp.vec2(value[0], wp.max(value[1], m.vapor[i][1]))
    return m.vapor[i]


@wp.kernel
def _exchange(
    indices: wp.array(dtype=int),
    incoming: float,
    temp: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
    phase: Phase,
    removed: wp.array(dtype=float),
):
    i = wp.tid()
    j = indices[i]
    out = temp[j] - incoming
    if phase.vapor.shape[0] > 0:
        out += phase.vapor[j][0]
        phase.vapor[j] = wp.vec2()
    removed[i] = out
    temp[j] = incoming
    history[j] = wp.vec4(incoming, incoming, 0.0, 0.0)


def _exact(grid, indices, incoming):
    if not len(indices):
        return 0.0
    idx = wp.array(indices, dtype=int, device=grid.device)
    out = wp.empty(len(indices), dtype=float, device=grid.device)
    wp.launch(
        _exchange,
        dim=idx.size,
        inputs=[idx, incoming, grid.t, grid.history, grid.phase, out],
        device=grid.device,
        record_tape=False,
    )
    # Each sample is a sensible + latent temperature equivalent. Reduce
    # in optical order, including on the GPU, without floating atomics.
    return float(np.sum(grid.cap.ravel()[indices] * out.numpy(), dtype=np.float64))


@wp.kernel
def _split(
    parents: wp.array(dtype=int),
    layers: wp.array(dtype=int),
    m: Components,
    first: int,
    selected: wp.array(dtype=int),
    props: wp.array(dtype=wp.vec2),
    labels: wp.array(dtype=wp.uint16),
    incoming: float,
    temp: wp.array(dtype=float),
    history: wp.array(dtype=wp.vec4),
    phase: Phase,
    removed: wp.array(dtype=wp.float64),
):
    """One writer per mixed parent. Latent heat follows water mass."""
    i = wp.tid()
    j = parents[i]
    n = m.nx / m.factor
    h = m.plane / (m.factor * m.factor)
    x = (j % n) * m.factor
    y = ((j % h) / n) * m.factor
    z = j / h
    capacity = wp.float64(0.0)
    water = wp.float64(0.0)
    sensible = wp.float64(0.0)
    latent = wp.float64(0.0)
    out = wp.float64(0.0)
    old = wp.vec2()
    if phase.vapor.shape[0] > 0:
        old = phase.vapor[j]
    dst = m.start[j]
    for k in range(layers[z], layers[z + 1]):
        for b in range(m.factor):
            for a in range(m.factor):
                optical = k * m.plane + (y + b) * m.nx + x + a
                tag = int(labels[optical])
                c = wp.float64(props[tag][0])
                w = wp.float64(props[tag][1])
                t = temp[j]
                dose = history[j]
                v = old
                if first == 0:
                    dose = past(m, dst, dose)
                    v = steam(m, dst, v)
                    if m.pending == 0:
                        t = m.t[dst]
                capacity += c
                water += w
                if selected[tag] != 0:
                    out += c * (wp.float64(t) - wp.float64(incoming))
                    if v[0] > 0.0 and w > wp.float64(0.0):
                        out += w * wp.float64(v[0]) / wp.float64(phase.available[j])
                    t = incoming
                    dose = wp.vec4(t, t, 0.0, 0.0)
                    v = wp.vec2()
                m.t[dst] = t
                m.history[dst] = dose
                m.vapor[dst] = v
                sensible += c * wp.float64(t)
                latent += w * wp.float64(v[0])
                dst += 1
    # The initial liquid and vapour are separate until the next step.
    # Project their total enthalpy onto the unchanged coarse thermal DOF.
    energy = sensible / capacity
    if water > wp.float64(0.0):
        energy += latent / water
    t_new = float(energy)
    if phase.vapor.shape[0] > 0:
        v_new = wp.clamp(t_new - phase.limit, 0.0, phase.available[j])
        phase.vapor[j] = wp.vec2(v_new, 0.0)
        t_new -= v_new
    temp[j] = t_new
    history[j] = wp.vec4(t_new, t_new, 0.0, 0.0)
    removed[i] = out


def _mixed(run, parents, chosen, incoming):
    """Separate only cells containing unresolved blood, outside any nest."""
    from .heat import LATENT_J_KG

    p, h, m = run.patch, run.heat, run._parts
    device = h.device
    z = parents // h.nxy
    edges = np.r_[0, np.cumsum(run.counts)].astype(np.int32)
    first = m.start is None
    if first:
        m.factor = run.factor
        m.nx = len(p.x)
        m.plane = m.nx * len(p.y)
        counts = run.counts[z] * run.factor**2
        starts = np.full(h.size, -1, np.int32)
        starts[parents] = np.cumsum(counts) - counts
        m.start = wp.array(starts, dtype=int, device=device)
        m.z0 = wp.array(np.repeat(edges[:-1], run.counts), dtype=int, device=device)
        n = int(counts.sum())
        m.t = wp.empty(n, dtype=float, device=device)
        m.history = wp.empty(n, dtype=wp.vec4, device=device)
        m.vapor = wp.empty(n, dtype=wp.vec2, device=device)
    props = np.array(
        [(q.thermal.capacity, q.thermal.water_kg_m3 * LATENT_J_KG) for q in p.tags],
        np.float32,
    )
    out = wp.empty(len(parents), dtype=wp.float64, device=device)
    wp.launch(
        _split,
        dim=len(parents),
        inputs=[
            wp.array(parents, dtype=int, device=device),
            wp.array(edges, dtype=int, device=device),
            m,
            int(first),
            wp.array(chosen, dtype=int, device=device),
            wp.array(props, dtype=wp.vec2, device=device),
            run._native,
            incoming,
            h.t,
            h.history,
            h.phase,
            out,
        ],
        device=device,
        record_tape=False,
    )
    m.pending = 0
    return float(out.numpy().sum() * p.xy**2 * p.dz * 1e-9)


def exchange(run, pieces, blood_c):
    p = run.patch
    mask = np.asarray(pieces)
    if mask.shape != (len(p.segments),) or (mask.size and mask.dtype.kind != "b"):
        raise ValueError("Expected one boolean per vessel segment")
    h = run.heat
    if not (
        -273.15 < blood_c < math.inf and (h.boiling_c is None or blood_c <= h.boiling_c)
    ):
        raise ValueError("Expected a finite liquid blood temperature in Celsius")
    if not mask.any():
        return
    chosen = np.array(
        [t.name == "blood" and t.region >= 0 and mask[t.region] for t in p.tags],
        np.int32,
    )
    indices = p.blood_index
    use = chosen[p.labels.ravel()[indices]].astype(bool)
    if not use.any():
        return
    z, y, x = np.unravel_index(indices, p.labels.shape)
    incoming = float(blood_c - h.initial_c)
    run._last_time = None
    if run.nest:
        (x0, y0, z0), (sx, sy, sz) = run.nest.window
        i, j, k = x - x0, y - y0, z - z0
        local = (i >= 0) & (i < sx) & (j >= 0) & (j < sy) & (k >= 0) & (k < sz)
        if (local & use).any():
            # Cooldown has already prolonged to h. Lift its temperature
            # and dose increments once before replacing fine lumen voxels.
            run._resolve()
            sub = ((k * sy + j) * sx + i)[local & use]
            h.refill_j += _exact(run.nest.fine, sub, incoming)
            run.nest.restrict()
        use = use & ~local
        if not use.any():
            return
    else:
        local = np.zeros_like(use)
    factor = run.factor
    zz = np.repeat(np.arange(len(run.counts)), run.counts)[z]
    parent = zz * h.nxy + (y // factor) * h.mesh.shape[2] + x // factor
    mixed = ~local & ((factor > 1) | (run.counts[zz] > 1))
    h.refill_j += _exact(h, parent[use & ~mixed], incoming)
    if (mixed & use).any():
        # Keep the same layout for subsequent exchanges of other segments.
        h.refill_j += _mixed(run, np.unique(parent[mixed]), chosen, incoming)
