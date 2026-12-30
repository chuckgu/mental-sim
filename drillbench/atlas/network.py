"""Illustrative branched hydraulic circuit and heterogeneous heat stencil.

Network pressure, tracer, dose and temperatures are dimensionless.
"""

import numpy as np
from scipy import ndimage as ndi

from ..scope.flow import Transport
from ..spine.anatomy import LO, SHAPE, STEP

ORIGIN = np.array([-10.0, -12.0, 14.0])
DX = 0.5
SH = (19, 19, 55)
GRID = np.moveaxis(np.indices(SH), 0, -1) * DX + ORIGIN
CELL = np.rint((GRID - LO) / STEP).astype(int)
VALID = ((CELL >= 0) & (CELL < SHAPE)).all(-1)
GATHER = tuple(CELL[VALID].T)
CONDUCTIVITY = np.array([0.20, 0.56, 0.29, 0.33, 0.22, 0.25])


class Network:
    def __init__(self, b):
        z = round((b.limit + 1.66) * 3) / 3
        root = np.array([-5.0, -8.0, z])
        pts = [root]
        self.edges = []
        for side in ((-1.0, 0.0, 0.0), (1.0, 0.6, 0.32), (1.0, -0.6, -0.32)):
            parent = 0
            for i in range(1, 9):
                pt = root + np.round(i * np.array(side)) / 3
                self.edges.append((parent, len(pts)))
                pts.append(pt)
                parent = len(pts) - 1
        self.xyz = np.array(pts)
        idx = np.rint((self.xyz - LO) / STEP).astype(int)
        self.cells = np.ravel_multi_index(idx.T, SHAPE)
        self.valid = b.initial.ravel()[self.cells] >= 0.5
        if not self.valid[0]:
            raise ValueError("Network anchor outside stock")
        self.broken = np.zeros(len(pts), bool)
        self.A = np.zeros((len(pts), len(pts)))
        for i, j in self.edges:
            c = 7.0 if j <= 8 else 4.0
            self.A[i, i] += c
            self.A[j, j] += c
            self.A[i, j] -= c
            self.A[j, i] -= c
        self.A[8, 8] += 2.5
        self.A[16, 16] += 0.42
        self.A[24, 24] += 0.42
        self.b = np.eye(len(pts))[8] * 2.5
        self.temp = np.zeros(SH)
        self.dose = np.zeros(SH)
        self.opened = None
        self.flow = Transport(seed=17, dye=False, center=[-5.0, -8.0])
        self.pressure = np.linalg.solve(self.A, self.b)
        self.rate = self.energy = self.max_balance = self.peak = 0.0
        self.sealed = np.zeros(len(pts))
        self.material = np.zeros(SH, "u1")
        self.peaks = np.zeros(6)
        self.flow_scale = 1.0
        self.tick_heat = False

    def update_material(self, w):
        tags = self.material
        tags.fill(0)
        tags[VALID] = w.stock.field[GATHER] >= 0.5
        soft = w.tissue
        for k, tag in enumerate((71, 63, 50, 53), 2):
            indices = soft.maps[tag]
            xyz = soft.rest[indices] + soft.u[indices]
            cell = np.rint((xyz - ORIGIN) / DX).astype(int)
            good = ((cell >= 0) & (cell < SH)).all(1)
            points = tuple(cell[good].T)
            tags[points] = np.where(tags[points] == 1, 1, k)

    def heat(self, w, dt):
        self.update_material(w)
        t = self.temp
        c = CONDUCTIVITY[self.material]
        diffusion = np.zeros_like(t)
        for axis in range(3):
            field, coef, change = [a.swapaxes(0, axis) for a in (t, c, diffusion)]
            link = 2 * coef[1:] * coef[:-1] / (coef[1:] + coef[:-1])
            flux = link * (field[1:] - field[:-1]) / DX**2
            change[1:] -= flux
            change[:-1] += flux
        t += dt * (diffusion - t * (0.88 + w.wash * np.where(self.material == 0, 2.8, 0.35)))
        if self.tick_heat:
            r2 = ((GRID - w.arm.tip) ** 2).sum(-1)
            t += dt * 5.1 * np.exp(-0.5 * r2 / 0.91**2)
            self.energy += dt
        self.peak = max(self.peak, float(t.max()))
        np.maximum.at(self.peaks, self.material.ravel(), t.ravel())
        self.dose += dt * np.maximum(t - 0.18, 0.0)
        self.sealed = np.clip(
            ndi.map_coordinates(self.dose, ((self.xyz - ORIGIN) / DX).T, order=1) / 0.32, 0.0, 1.0
        )

    def step(self, w, new, heat):
        now = w.tick * 0.002
        dt = now - self.flow.t
        self.tick_heat = heat and w.tool == "probe" and w.rotor < 0.05
        if self.tick_heat or self.peak:
            self.heat(w, dt)
        pos = w.stock.xyz.reshape(-1, 3)[new]
        self.flow.center[:] = w.arm.tip[:2]
        self.flow.step(now, pos, w.rotor, w.wash)
        leak = 0.28 * self.broken * (1.0 - self.sealed)
        self.pressure = np.linalg.solve(self.A + np.diag(leak), self.b)
        out = leak * self.pressure
        self.rate = float(out.sum() * 32.0 * self.flow_scale)
        balance = (
            2.5 * (1.0 - self.pressure[8])
            - 0.42 * (self.pressure[16] + self.pressure[24])
            - out.sum()
        )
        self.max_balance = max(self.max_balance, abs(float(balance)))
        if self.rate > 1.0e-9:
            rng = self.flow.rng
            p = self.xyz[rng.choice(len(out), size=12, p=out / out.sum())] + rng.normal(
                0, 0.06, (12, 3)
            )
            self.flow._emit(p, self.rate * dt, 1)
        if len(new):
            self.broken |= np.isin(self.cells, new) & self.valid
            if self.opened is None and self.broken.any():
                self.opened = now
