"""Transport connectivity and conservative volume exclusion on the carrier grid.

The moving cuts produce *weighted* samples. Their volume cannot fit in the
arbitrarily small fluid pockets of a rasterized cutter. Neither emptying them
to a sink nor detecting global conservation alone is a local solution.
"""

from dataclasses import replace
import math
import numpy as np

from ..engine import wp
from .current import FREE, STOCK, WALL, POCKET
from .cloud import ASPIRATED, DEPOSITED, SUSPENDED
from .particles import _cell, _centre, _id, _decode, _neighbor, CAP

PACKING = 0.60


def subdivide(source, h, *, max_extinction_mm2=0.0):
    """Split quadrature weights, never the represented grains or the cut."""
    limit = min(h, 1 / 9) ** 3 * 0.50
    if max_extinction_mm2:
        if not 1.0e-5 <= max_extinction_mm2 <= 1.0:
            raise ValueError("Invalid optical quadrature limit")
        # A packet of volume V has suspended extinction area 3V/d. Refine
        # before the physical discharge, so the extra samples travel and
        # settle independently and are not replicas in the image.
        limit = np.minimum(limit, max_extinction_mm2 * source.diameter_mm / 3.0)
    count = np.maximum(1, np.ceil(source.volume_mm3 / limit).astype(np.int64))
    if count.max(initial=0) <= 1:
        return source
    if count.sum() > 3_000_000:
        raise ValueError("Transport packet budget exceeded")
    ix = np.repeat(np.arange(count.size), count)
    return replace(
        source,
        time_s=source.time_s[ix],
        position_mm=source.position_mm[ix],
        velocity_mm_s=source.velocity_mm_s[ix],
        diameter_mm=source.diameter_mm[ix],
        density=source.density[ix],
        volume_mm3=(source.volume_mm3 / count)[ix],
        phase=source.phase[ix],
    )


@wp.kernel
def _seeds(
    kind: wp.array3d(dtype=int), ports: wp.array3d(dtype=int), par: wp.array(dtype=int)
):
    # Two wall cells serve as roots: 0 for the inlet, 1 for the rooms.
    i, j, k = wp.tid()
    idx = (i * kind.shape[1] + j) * kind.shape[2] + k
    if idx == 1:
        par[idx] = 1
    elif kind[i, j, k] != FREE:
        par[idx] = -1
    elif i == 1 and ports[0, j, k] == 1:
        par[idx] = 0
    else:
        par[idx] = idx


@wp.func
def _root(par: wp.array(dtype=int), coord: int):
    a = int(coord)
    while a > 0:
        b = par[a]
        if b == a:
            break
        a = b
    return a


@wp.func
def _join(par: wp.array(dtype=int), left: int, right: int):
    a = _root(par, left)
    b = _root(par, right)
    while a != b and a >= 0 and b >= 0:
        x = wp.max(a, b)
        y = wp.min(a, b)
        # Monotone union to the smaller index. Only roots can be hooked.
        prev = wp.atomic_cas(par, x, x, y)
        if prev == x:
            break
        a = _root(par, prev)
        b = _root(par, y)


@wp.kernel
def _links(
    kind: wp.array3d(dtype=int), room: wp.array3d(dtype=int), par: wp.array(dtype=int)
):
    i, j, k = wp.tid()
    if kind[i, j, k] != FREE:
        return
    row = kind.shape[2]
    plane = kind.shape[1] * row
    idx = i * plane + j * row + k
    if kind[i - 1, j, k] == FREE:
        _join(par, idx, idx - plane)
    if kind[i, j - 1, k] == FREE:
        _join(par, idx, idx - row)
    if kind[i, j, k - 1] == FREE:
        _join(par, idx, idx - 1)
    if room[i, j, k] == 1:
        _join(par, idx, 1)


@wp.kernel
def _connected(
    kind: wp.array3d(dtype=int),
    par: wp.array(dtype=int),
    out: wp.array3d(dtype=int),
    space: wp.array3d(dtype=int),
):
    i, j, k = wp.tid()
    label = kind[i, j, k]
    held = label
    if label == FREE:
        root = _root(par, (i * kind.shape[1] + j) * kind.shape[2] + k)
        if root != 0:
            label = POCKET
        if root > 1:
            held = POCKET
    out[i, j, k] = label
    space[i, j, k] = held


class Inlet:
    """Six-connected component of the actual inlet. Does not alter fluid faces.

    `kind` calls all other water a pocket. `room` marks cells of a real space,
    such as the one below a lamina. In `space` they count as water even while
    the burr plugs the only way in, so powder may stay there. Closed water
    without a room is an unresolved gap between tool and bone.
    """

    def __init__(self, f):
        self.water = f
        self.room = wp.zeros(f.box.shape, dtype=int, device=f.device)
        self.kind = wp.zeros(f.box.shape, dtype=int, device=f.device)
        self.space = wp.zeros(f.box.shape, dtype=int, device=f.device)
        self.parent = wp.zeros(math.prod(f.box.shape), dtype=int, device=f.device)

    def refresh(self):
        f = self.water

        def run(kernel, *args):
            wp.launch(
                kernel, f.box.shape, inputs=args, device=f.device, record_tape=False
            )

        run(_seeds, f.kind, f.section, self.parent)
        f.seed(self.parent)
        run(_links, f.kind, self.room, self.parent)
        run(_connected, f.kind, self.parent, self.kind, self.space)


# Upper-rounded units of one fluid cell. Sums are integer and order independent.


@wp.struct
class _History:
    released: wp.array(dtype=int)
    recent: wp.array(dtype=wp.int64)
    hits: wp.array2d(dtype=int)


@wp.kernel
def _bins(
    position: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    origin: wp.vec3,
    h: float,
    ny: int,
    nz: int,
    weight: wp.array(dtype=wp.int64),
    amount: wp.array(dtype=wp.int64),
    keys: wp.array(dtype=int),
    order: wp.array(dtype=int),
    when: int,
    history: _History,
    ids: wp.array(dtype=int),
):
    i = wp.tid()
    a = ids[i]
    cell = int(0)
    if status[a] < ASPIRATED:
        cell = _id(_cell(position[a], origin, h), ny, nz)
        wp.atomic_add(amount, cell, weight[a])
        if when - history.released[a] <= 1000:
            wp.atomic_add(history.recent, cell, weight[a])
    keys[i] = cell
    order[i] = a


@wp.kernel
def _overfull(
    keys: wp.array(dtype=int),
    n: int,
    amount: wp.array(dtype=wp.int64),
    kind: wp.array(dtype=int),
    flags: wp.array(dtype=int),
):
    i = wp.tid()
    cell = keys[i]
    flags[i] = int(
        cell > 0
        and (i + 1 == n or keys[i + 1] != cell)
        and (amount[cell] > wp.int64(CAP) or kind[cell] != FREE)
    )


@wp.kernel
def _compact(
    flags: wp.array(dtype=int),
    prefix: wp.array(dtype=int),
    n: int,
    pending: wp.array(dtype=int),
    stats: wp.array(dtype=int),
):
    i = wp.tid()
    if flags[i] > 0:
        pending[prefix[i] - 1] = i
    if i == n - 1:
        stats[0] = prefix[i]


@wp.func
def _supported(kind: wp.array(dtype=int), key: int):
    return kind[key - 1] == STOCK or kind[key - 1] == WALL


@wp.func
def _move(
    a: int,
    cell: int,
    dest: int,
    hops: int,
    w: wp.int64,
    position: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    changed: wp.array(dtype=int),
    when: int,
    amount: wp.array(dtype=wp.int64),
    kind: wp.array(dtype=int),
    ny: int,
    nz: int,
    origin: wp.vec3,
    h: float,
    stats: wp.array(dtype=int),
    moved: wp.array(dtype=wp.int64),
    history: _History,
):
    # Each source packet is moved only by its own cell group, at most once
    # in this projection. Keep the unmodified pre-redistribution recent bins.
    history.hits[a, 0] += 1
    age = when - history.released[a]
    if age <= 1000:
        history.hits[a, 1] += 1
        if history.recent[cell] > wp.int64(CAP):
            history.hits[a, 2] += 1
        if age == 0:
            history.hits[a, 3] += 1
        if kind[cell] != FREE:
            history.hits[a, 4] += 1
    centre = _centre(_decode(dest, ny, nz), origin, h)
    # Reproducible within-cell quadrature to avoid co-locating a whole group.
    u = wp.rand_init(7, a)
    pos = centre + h * wp.vec3(
        wp.randf(u, -0.49, 0.49), wp.randf(u, -0.49, 0.49), wp.randf(u, -0.49, 0.49)
    )
    if status[a] == DEPOSITED:
        if not _supported(kind, dest):
            status[a] = SUSPENDED
            changed[a] = when
        else:
            pos[2] = centre[2] - 0.4999 * h
    position[a] = pos
    amount[cell] -= w
    amount[dest] += w
    wp.atomic_add(moved, 0, w)
    if kind[cell] != FREE:
        wp.atomic_add(moved, 1, w)
    wp.atomic_add(stats, 2, 1)
    wp.atomic_max(stats, 3, hops)


@wp.kernel
def _local(
    keys: wp.array(dtype=int),
    order: wp.array(dtype=int),
    position: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    changed: wp.array(dtype=int),
    when: int,
    weight: wp.array(dtype=wp.int64),
    amount: wp.array(dtype=wp.int64),
    kind: wp.array(dtype=int),
    ny: int,
    nz: int,
    origin: wp.vec3,
    h: float,
    stats: wp.array(dtype=int),
    pending: wp.array(dtype=int),
    moved: wp.array(dtype=wp.int64),
    history: _History,
    color: int,
):
    # The six neighbours have residues +/-1, +/-2, +/-3 modulo 7.
    # In any one pass the sets of seven affected cells are disjoint.
    i = wp.tid()
    if i >= stats[0] or pending[i] < 0:
        return
    t = pending[i]
    cell = keys[t]
    c = _decode(cell, ny, nz)
    if (c[0] + 2 * c[1] + 3 * c[2]) % 7 != color:
        return
    cap = wp.int64(CAP)
    limit = cap
    if kind[cell] != FREE:
        limit = wp.int64(0)
    while t >= 0 and keys[t] == cell and amount[cell] > limit:
        a = order[t]
        w = weight[a]
        best = cap + cap
        dest = int(0)
        for d in range(6):
            target = _id(_neighbor(c, d), ny, nz)
            if kind[target] == FREE:
                used = amount[target]
                if used + w <= cap:
                    if status[a] == DEPOSITED and not _supported(kind, target):
                        used += cap
                    if used < best or dest == 0:
                        dest = target
                        best = used
        if dest == 0:
            break
        _move(
            a,
            cell,
            dest,
            1,
            w,
            position,
            status,
            changed,
            when,
            amount,
            kind,
            ny,
            nz,
            origin,
            h,
            stats,
            moved,
            history,
        )
        t -= 1
    if amount[cell] <= limit:
        t = -1
    pending[i] = t


@wp.kernel
def _spill(
    keys: wp.array(dtype=int),
    order: wp.array(dtype=int),
    position: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    changed: wp.array(dtype=int),
    when: int,
    weight: wp.array(dtype=wp.int64),
    amount: wp.array(dtype=wp.int64),
    kind: wp.array(dtype=int),
    ny: int,
    nz: int,
    origin: wp.vec3,
    h: float,
    stats: wp.array(dtype=int),
    pending: wp.array(dtype=int),
    queue: wp.array(dtype=int),
    distance: wp.array(dtype=int),
    moved: wp.array(dtype=wp.int64),
    history: _History,
):
    # Sparse correction. Cell groups are processed in ascending ID, newest
    # release first. No race for free volume shared by several source cells.
    count = stats[0]
    cap = wp.int64(CAP)
    for i in range(count):
        t = pending[i]
        if t < 0:
            continue
        cell = keys[t]
        limit = cap
        if kind[cell] != FREE:
            limit = wp.int64(0)
        queue[0] = cell
        distance[cell] = 1
        end = int(1)
        wave = int(0)
        while t >= 0 and keys[t] == cell and amount[cell] > limit:
            a = order[t]
            w = weight[a]
            dest = int(0)
            # Breadth first through *free faces*. Only the contact voxel itself
            # can be non-free. Never step through a second stock voxel.
            k = int(1)
            while dest == 0:
                if k == end:
                    if wave == end:
                        break
                    stop = int(end)
                    for q in range(wave, stop):
                        site = queue[q]
                        c = _decode(site, ny, nz)
                        for d in range(6):
                            target = _id(_neighbor(c, d), ny, nz)
                            if kind[target] == FREE and distance[target] == 0:
                                queue[end] = target
                                distance[target] = distance[site] + 1
                                end += 1
                    wave = stop
                    if end == stop:
                        break
                depth = distance[queue[k]]
                best = cap + cap
                while k < end and distance[queue[k]] == depth:
                    key = queue[k]
                    used = amount[key]
                    if used + w <= cap:
                        # Prefer lateral redistribution over resuspension.
                        if status[a] == DEPOSITED and not _supported(kind, key):
                            used += cap
                        if used < best or dest == 0:
                            dest = key
                            best = used
                    k += 1
            if dest == 0:
                stats[1] += 1
                break
            _move(
                a,
                cell,
                dest,
                distance[dest] - 1,
                w,
                position,
                status,
                changed,
                when,
                amount,
                kind,
                ny,
                nz,
                origin,
                h,
                stats,
                moved,
                history,
            )
            t -= 1
        for q in range(end):
            distance[queue[q]] = 0


@wp.kernel
def _deposits(
    position: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    origin: wp.vec3,
    h: float,
    ny: int,
    nz: int,
    weight: wp.array(dtype=wp.int64),
    bed: wp.array(dtype=wp.int64),
    ids: wp.array(dtype=int),
):
    a = ids[wp.tid()]
    if status[a] == DEPOSITED:
        cell = _id(_cell(position[a], origin, h), ny, nz)
        wp.atomic_add(bed, cell, weight[a])


@wp.kernel
def _peak(amount: wp.array(dtype=wp.int64), stats: wp.array(dtype=int)):
    i = wp.tid()
    if amount[i] > wp.int64(0):
        wp.atomic_max(stats, 4, int(wp.min(wp.int64(2000000000), amount[i])))


class Packing:
    """End-of-interval non-overlap projection for weighted parcels."""

    def __init__(self, particles, fill=PACKING, *, exponent=0.0):
        if not 0.5 <= fill <= 0.64:
            raise ValueError("Unsupported packing assumption")
        self.fill = fill
        self.p = particles
        f = particles.water
        self.device = f.device
        self.scale = CAP / (fill * f.box.pitch**3)
        weight = np.ceil(particles.source.volume_mm3 * self.scale).astype(np.int64)
        if weight.max(initial=0) > CAP:
            raise ValueError("Subdivide large transport weights first")
        self.weight = wp.array(weight, dtype=wp.int64, device=self.device)
        cells = math.prod(f.box.shape)
        n = max(len(weight), 1)

        def alloc(k, dtype=int):
            return wp.zeros(k, dtype=dtype, device=self.device)

        self.amount = alloc(cells, wp.int64)
        particles.bed = alloc(cells, wp.int64)
        self.keys, self.order = alloc(2 * n), alloc(2 * n)
        self.flags, self.prefix, self.pending = alloc(n), alloc(n), alloc(n)
        self.queue, self.distance = alloc(cells), alloc(cells)
        self.stats, self.moved = alloc(5), alloc(2, wp.int64)
        self._history = _History()
        self._history.released = particles.release_us
        self._history.recent = alloc(cells, wp.int64)
        self._history.hits = alloc((n, 5))
        self.concentration = None
        if exponent:
            from .suspension import Concentration

            self.concentration = Concentration(particles, fill, exponent)

    def enforce(self, kind):
        p = self.p
        if not p.end:
            return
        # Finished packets are left out. They would all sort into cell zero.
        p.roster.sync(p.end)
        n, ids = p.roster.count, p.roster.ids
        f = p.water
        _, ny, nz = f.box.shape
        h = f.box.pitch
        self.amount.zero_()
        self._history.recent.zero_()

        def launch(fn, m, *args):
            wp.launch(fn, m, inputs=list(args), device=self.device, record_tape=False)

        launch(
            _bins,
            n,
            p.position,
            p.status,
            f.origin,
            h,
            ny,
            nz,
            self.weight,
            self.amount,
            self.keys,
            self.order,
            p.time_us,
            self._history,
            ids,
        )
        flat = kind.flatten()
        if n:
            wp.utils.radix_sort_pairs(self.keys, self.order, n)
            launch(_overfull, n, self.keys, n, self.amount, flat, self.flags)
            wp.utils.array_scan(self.flags[:n], self.prefix[:n])
            launch(_compact, n, self.flags, self.prefix, n, self.pending, self.stats)
        else:
            self.stats[:1].zero_()
        for color in range(7):
            launch(
                _local,
                n,
                self.keys,
                self.order,
                p.position,
                p.status,
                p.changed,
                p.time_us,
                self.weight,
                self.amount,
                flat,
                ny,
                nz,
                f.origin,
                h,
                self.stats,
                self.pending,
                self.moved,
                self._history,
                color,
            )
        launch(
            _spill,
            1,
            self.keys,
            self.order,
            p.position,
            p.status,
            p.changed,
            p.time_us,
            self.weight,
            self.amount,
            flat,
            ny,
            nz,
            f.origin,
            h,
            self.stats,
            self.pending,
            self.queue,
            self.distance,
            self.moved,
            self._history,
        )
        launch(_peak, self.amount.size, self.amount, self.stats)
        p.bed.zero_()
        launch(
            _deposits,
            n,
            p.position,
            p.status,
            f.origin,
            h,
            ny,
            nz,
            self.weight,
            p.bed,
            ids,
        )

        if self.concentration is not None:
            self.concentration.update(p, self.weight)

    def history(self):
        """Volume-weighted concentration of corrections. Counters never steer motion."""
        h = self._history.hits.numpy()[: self.p.end]
        v = self.p.source.volume_mm3[: self.p.end]
        total, recent, overload, newborn, solid = v @ h
        half = 0.0
        if total:
            # Minimum share of released volume generating half of all moves
            # by volume. Interpolate within the last equal-frequency group.
            counts = np.bincount(h[:, 0], weights=v)[::-1]
            k = np.arange(len(counts) - 1, -1, -1)
            cumulative = np.cumsum(counts * k)
            i = np.searchsorted(cumulative, total * 0.5)
            half = (
                counts[:i].sum() + counts[i] - (cumulative[i] - total * 0.5) / k[i]
            ) / v.sum()
        return dict(
            total_mm3=float(total),
            first_ms_mm3=float(recent),
            young_overload_mm3=float(overload),
            release_mm3=float(newborn),
            young_in_solid_mm3=float(solid),
            max_moves=int(h[:, 0].max(initial=0)),
            half_share=float(half),
        )

    def report(self):
        _, failed, count, hops, peak = map(int, self.stats.numpy())
        if failed or peak > CAP:
            raise RuntimeError(
                f"Inaccessible volume at {failed} points, peak fill {self.fill * peak / CAP:g}"
            )
        moved, contact = self.moved.numpy() / self.scale
        return dict(
            limit=self.fill,
            max_fill=self.fill * peak / CAP,
            corrections=count,
            max_hops=hops,
            displaced_mm3=float(moved),
            contact_mm3=float(contact),
        )
