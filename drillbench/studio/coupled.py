"""Continuous L4 test fixture. No synthetic bone window, no tool teleport."""

from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linprog

from ..atlas.env import Episode, MAX_STEPS, HOME, TOOLS
from ..layers.patch import Patch
from ..layers.physics import Tissue, kernel
from ..spine.anatomy import LO, HI, STEP
from ..transfer.scene import part

ENGINE = "atlas-l4-layers/1"
TASK = "l4-contact/1"
PROGRAMS = {
    "contact": "절삭 후 인대 접촉",
    "partial": "부분 절삭 후 탐침",
    "intact": "무절삭 대조군",
}


def requests(w, policy):
    # Synthetic, open-loop stress test. Retain exactly the same tool exchange
    # time and probe inputs in both controls. Times include no lag correction.
    travel = HOME[2] - w.bone.bottom
    approach = round((travel - 0.45) / 0.4)
    count = {"intact": 0, "partial": approach // 2, "contact": approach}[policy]
    retract = int(np.ceil(approach * 0.4 / 1.8)) + 1
    probe = round((travel - w.tissue.p.fit[0] + 0.1) / 0.7)
    plan = (
        ["drill"] * count
        + ["hold"] * (approach - count)
        + ["lift"] * retract
        + ["mount_probe"]
        + ["lower"] * probe
        + ["hold"] * 3
    )
    return plan + ["lift"] * (MAX_STEPS - len(plan))


# Atlas labels correspond to the four v13 networks in this order.
LABELS = (50, 53, 63, 71)


def local_band(bone):
    """Bound one tilted sheet and the deeper structures inside an empty CT band."""
    # Inspect all labelled vertebrae here, including fixed neighbours of L4.
    mask = ndi.gaussian_filter((bone.labels > 0).astype("f"), 0.65)
    x, y = np.mgrid[-5.6:0.01:0.2, -9.5:-5.49:0.2].reshape(2, -1)
    levels = np.arange(-10, 6.01, 0.1)
    z = bone.bottom + levels
    xyz = np.stack(np.broadcast_arrays(x[:, None], y[:, None], z), axis=0)
    occupied = (
        ndi.map_coordinates(mask, xyz + bone.center[:, None, None], order=1) >= 0.45
    )
    # Follow the free component containing a shared reference plane. Some
    # canals are sloped, so fit several candidate seed planes before choosing.
    basis = np.stack([np.ones_like(x), x + 5, y + 8], axis=1)
    upper = np.column_stack((basis, np.zeros_like(x)))
    lower = np.column_stack((-basis, np.full_like(x, 6.55)))
    best = None
    for intercept, slope in [
        (-3.7, 0.45),
        (-4.4, 0.7),
        (-3.5, 0.0),
        (-5.0, 0.4),
        (-4, 1.0),
    ]:
        anchor = intercept + slope * (x + 5)
        ceil = np.where(occupied & (levels >= anchor[:, None]), levels, 6).min(1)
        floor = np.where(occupied & (levels < anchor[:, None]), levels, -10).max(1)
        fit = linprog(
            [-1, 0, 0, -1.2],
            A_ub=np.vstack((upper, lower)),
            b_ub=np.r_[ceil - 0.60, -floor - 0.60],
            bounds=[(-6.0, 0.0), (-1, 1), (-0.8, 0.8), (0.4, 1.0)],
            method="highs",
        )
        if fit.success and (best is None or fit.fun < best.fun):
            best = fit
            if fit.x[3] > 0.999:
                break
    if best is None:
        raise ValueError("No free tissue band for CT " + bone.meta["case"])
    return best.x, mask


class FittedPatch(Patch):
    """Transform material vertices before v13 builds rest lengths and attachments."""

    def __init__(self, b):
        self.fit, mask = local_band(b)
        self.mask = mask
        self.neighbor = ndi.gaussian_filter(
            ((b.labels > 0) & (b.labels != 23)).astype("f"), 0.65
        )
        # Muscle bundles lie on the outer surface, not below the posterior bone.
        grid = np.mgrid[-10:0, -12:-3, 14:78].reshape(3, -1).T
        labels = b.labels[tuple((grid + b.center).T)]
        fixed = ((grid < LO) | (grid > HI)).any(axis=1) | (labels != 23)
        self.fixed_bone = grid[fixed & (labels != 0)].astype(float)
        self.heights = []
        for cx in (-9.32, -0.68):
            cloud = np.mgrid[cx - 1.6 : cx + 1.61 : 0.2, -10.7:-5.29:0.2, 27:75:0.25]
            inside = (
                ndi.map_coordinates(
                    mask, cloud + b.center[:, None, None, None], order=1
                )
                > 0.42
            )
            self.heights.append(
                max(33.0, cloud[2][inside].max(initial=0)) - b.bottom + 2.35
            )
        super().__init__(b.meta["case"], source=b)
        self.center = np.array([-5.0, -8.0, b.bottom])

    def node(self, tag, point, fix):
        x, y, z = point
        y *= 0.24 if y < 0 else 0.42
        if tag == 3:
            z += self.heights[int(x > 0)] - 2.85
        else:
            x = x * 0.56 + 2.15
            h, dx, dy, scale = self.fit
            z = h + dx * x + dy * y + (z - 0.7) * scale
        return super().node(tag, (x, y, z), fix)


@lru_cache(maxsize=12)
def template(b):
    return FittedPatch(b)


def shaft_radius(r):
    return min(r * 0.75, 1.08)


class Layers:
    """Atlas-facing view of the v13 material, in fixture coordinates."""

    def __init__(self, bone):
        self.bone = bone
        self.p = p = self._template(bone)
        self.w = w = Tissue(p)
        self.advance = kernel(studio=True)
        self.ids = np.take(LABELS, p.tags)
        self.active = np.ones(len(self.ids), bool)
        self.maps = dict(zip(LABELS, p.maps))
        self.force = np.zeros(3)
        self.peak = np.zeros(3)
        self.protected = self.peak_load = self.peak_probe_load = 0.0
        self.peak_ligament = self.load = self.max_force_step = self.peak_drill_load = (
            0.0
        )
        self.first_touch = None
        self.constrained = 0
        # Settle the prestretched sheet with the tool absent. Keep memory
        # and positions, and measure displacement from this unloaded state.
        for _ in range(125):
            self._integrate(np.array([0.0, 0.0, 70.0]), 0.0, 0.0)
        self.rest = w.q + p.center
        self.u = np.zeros_like(w.q)
        self.awake = False

    def _template(self, bone):
        return template(bone)

    def _near(self, state, tip, r):
        d = self.w.q - tip
        radial = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        return np.any(radial + np.minimum(d[:, 2], 0) ** 2 < (r + 0.36) ** 2)

    def _integrate(self, tip, r, shaft):
        w = self.w
        w.last.fill(0.0)
        rc = self.advance(
            len(w.q),
            len(w.active),
            0.004,
            r,
            0.0,
            0.0,
            *w.pointers,
            tip.ctypes.data,
            w.last.ctypes.data,
            shaft,
        )
        if rc:
            raise RuntimeError("Fitted tissue integration failed")

    def step(self, state, r, move):
        p, w = self.p, self.w
        tip = np.ascontiguousarray(state.arm.tip - p.center, dtype=float)
        # Defer dynamics at equilibrium while no part of the tool can touch.
        if not self.awake:
            if not self._near(state, tip, r):
                return
            self.awake = True
        if move == "slice":
            w.cut(tip, tip if w.previous is None else w.previous)
        w.previous = tip
        old = w.q.copy()
        self._integrate(tip, r, shaft_radius(r))
        # Unilateral contact. A new node position inside the current stock
        # or another vertebra is rejected. Anchors stay at their rest points.
        world = w.q + p.center
        moved = np.max(np.abs(world - self.rest), axis=1) > 0.12
        if moved.any():
            xyz = world[moved]
            q = ndi.map_coordinates(p.mask, (xyz + self.bone.center).T, order=1)
            inside = ((xyz >= LO) & (xyz <= HI)).all(axis=1)
            if inside.any():
                coords = ((xyz[inside] - LO) / STEP).T
                q[inside] = np.maximum(
                    ndi.map_coordinates(
                        state.stock.field, coords, order=1, mode="nearest"
                    ),
                    ndi.map_coordinates(
                        p.neighbor, (xyz[inside] + self.bone.center).T, order=1
                    ),
                )
            hit = np.flatnonzero(moved)[q >= 0.48]
            w.q[hit] = old[hit]
            self.constrained += len(hit)
        self.u[:] = w.q + p.center - self.rest
        w.elapsed += 0.004
        self.max_force_step = max(
            self.max_force_step, float(np.linalg.norm(self.force - w.last[:3]))
        )
        self.force[:] = w.last[:3]
        self.protected = float(w.last[3] + w.last[4])
        self.peak_load = max(self.peak_load, self.protected)
        self.load = float(w.last[5])
        self.peak_ligament = max(self.peak_ligament, self.load)
        if state.tool == "drill":
            self.peak_drill_load = max(self.peak_drill_load, self.load)
        if state.tool == "probe":
            self.peak_probe_load = max(self.peak_probe_load, self.load)
            if self.load > 1e-6 and self.first_touch is None:
                self.first_touch = state.tick * 0.002
        np.maximum(self.peak, np.abs(self.u).max(axis=0), out=self.peak)

    def motion(self, tag):
        return float(np.linalg.norm(self.u[self.maps[tag]], axis=1).max(initial=0))

    def meshes(self):
        p = self.p
        pos = self.w.q + p.center
        for tag, faces in zip(LABELS, p.faces):
            if tag == 63 and self.w.cut_at is not None:
                pairs = p.seam_pairs[self.w.active[p.seams] == 0]
                x = p.rest[pairs, 0]
                starts = x[np.abs(x[:, 0] - x[:, 1]) > 0.01].min(axis=1)
                cut = np.rint((starts - 2.15) / (0.56 * 0.46)).astype(int) + 10
                faces = faces[~np.isin(p.bridges, cut)]
            yield part(pos, faces, tag)


class Coupled(Episode):
    """One arm, stock, tissue graph and tracer state throughout a trial."""

    def snapshot(self):
        # A v13 integrator owns raw pointers. Recreate the state from the
        # Studio request log instead of copying those pointers.
        return (
            self,
            self.pending,
            tuple(row["request"] for row in self.history),
            self.lags.copy(),
        )

    def restore(self, saved):
        owner, pending, actions, lags = saved
        if owner is not self:
            raise ValueError("Snapshot belongs to another episode")
        self.__init__(self.lab, self.bone.meta["case"], False)
        for cmd, lag in zip(actions, lags, strict=True):
            self.step(cmd, lag=lag, render=False)
        if pending != self.pending:
            raise RuntimeError("Inconsistent delay queue")

    def step(self, request, *, lag=0, render=True):
        row = super().step(request, lag=lag, render=render)
        self.lags.append(lag)
        return row

    def _make_tissue(self):
        self.lags = []
        return Layers(self.bone)

    def _tissue_step(self, tip, r, move):
        if self.tick % 2 == 0:
            self.tissue.step(self, r, move)

    def _blocked(self, target, r, move, spin, v):
        if move in ("lift", "hold", "rinse", "heat"):
            return False
        return self.collision(target, self.tool, spin=spin, margin=0.12)

    def collision(self, target, tool, *, spin=False, margin=0.0):
        # Nominal tool axis along +Z. Resolve active L4 samples separately
        # from fixed CT samples above or next to the cutting grid.
        r = TOOLS[tool]
        radius = r + margin if tool != "blade" else 1.19 + margin
        shaft_r = shaft_radius(r) + margin
        fixed = self.tissue.p.fixed_bone
        if len(fixed):
            dx, dy, dz = (fixed - target).T
            d2 = dx * dx + dy * dy
            if np.any(
                (d2 + dz * dz < (radius + 0.5) ** 2)
                | ((dz >= 0) & (dz <= 37) & (d2 < (shaft_r + 0.5) ** 2))
            ):
                return True
        i, j, k = np.rint((target - LO) / STEP).astype(int)
        width = 6
        sl = (
            slice(max(i - width, 0), i + width + 1),
            slice(max(j - width, 0), j + width + 1),
            slice(max(k - width, 0), None),
        )
        xx, yy, zz = self.bone.axes
        x, y, z = target
        radial = (xx[sl[0]] - x)[:, None] ** 2 + (yy[sl[1]] - y) ** 2
        dz = zz[sl[2]] - z
        shaft = (radial[:, :, None] < (shaft_r) ** 2) & (dz > 0)
        if spin:
            # The rotating cutting head is allowed to engage the workpiece.
            collision = shaft & (dz > r)
        else:
            collision = shaft | (radial[:, :, None] + dz**2 < (radius) ** 2)
        return np.any((self.stock.field[sl] >= 0.5) & collision)

    def record(self):
        row = super().record()
        t = self.tissue
        row.update(
            ligament_cut=int((t.w.active == 0).sum()),
            ligament_load=t.load,
            peak_ligament_load=t.peak_ligament,
            peak_drill_load=t.peak_drill_load,
            peak_probe_load=t.peak_probe_load,
            first_touch=t.first_touch,
            soft_force=float(np.linalg.norm(t.force)),
            max_force_step=t.max_force_step,
            constrained=t.constrained,
        )
        return row
