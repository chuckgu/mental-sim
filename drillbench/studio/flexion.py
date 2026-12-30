"""Implicit deformation of an uncut volume under a tool and surface loads.

Specimen coordinates in mm, upward z positive. Time in seconds. A trial
keeps its own state until both the tissue and the arm accept the step.
"""

from dataclasses import dataclass, replace
import itertools

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from .contact_field import Skin, PENALTY
from .mouth_patch import upper_faces
from .tetra_mesh import Elastic, volume
from .tetra_solid import Solid, descent
from .tissue_fixture import specimen


def exterior(mesh, upper):
    """Use the diagonal of the actual volume, including alternating bricks."""
    faces = mesh.cells[:, list(itertools.combinations(range(4), 3))].reshape(-1, 3)
    faces = faces[np.isin(faces, upper).all(axis=1)]
    f, n = np.unique(np.sort(faces, axis=1), return_counts=True, axis=0)
    out = f[n == 1]
    a, b, c = mesh.points_mm[out.T]
    reverse = np.cross(b - a, c - a)[:, 2] < 0
    out[reverse] = out[reverse, ::-1]
    return out


@dataclass(slots=True)
class Trial:
    x: np.ndarray
    velocity: np.ndarray
    tools: tuple
    loads: list
    iterations: int
    min_j: float
    residual_n: float
    elastic_n_mm: float
    potential_n_mm: float
    total_n_mm: float
    external_n_mm: float
    viscous_n_mm: float
    backward_n_mm: float
    error_n_mm: float


class Body:
    def __init__(
        self,
        name,
        floor_mm,
        *,
        material=Elastic(),
        damping=0.10,
        subdivisions=8,
        penalty=PENALTY,
    ):
        if (
            name not in ("ligament", "dura")
            or not 0.0 < floor_mm < np.inf
            or not 0.0 <= damping < 1.0
        ):
            raise ValueError("Expected a supported window tissue and depth")
        t = specimen(name)
        mesh = volume(t)
        top = np.unique(upper_faces(t))
        shift = np.array([0.0, 0.0, -floor_mm - t.rest[top, 2].max()])
        mesh = replace(mesh, points_mm=mesh.points_mm + shift)
        self.solid = s = Solid(mesh, material)
        self.skin = Skin(
            s.points, exterior(mesh, top), subdivisions=subdivisions, penalty=penalty
        )
        self.name = name
        self.rest = s.points
        self.x = self.rest.copy()
        self.velocity = np.zeros_like(self.x)
        self.peak_mm = 0.0
        # Lump mass in N s^2/mm. Rayleigh damping of the first mode and
        # at ten times its angular frequency. Freeze the rest tangent here.
        m = np.bincount(
            s.cells.ravel(),
            weights=np.repeat(mesh.density_kg_m3 * 1e-12 * s.volume / 4, 4),
        )
        self.mass = m[:, None]
        self._m = sparse.diags(np.repeat(m, 3), format="csr")
        k = s.tangent(s.points)
        i = s.free
        mode = eigsh(
            k[i, :][:, i],
            k=1,
            M=self._m[i, :][:, i],
            sigma=0.0,
            v0=np.cos(np.arange(len(i))),
            which="LM",
            return_eigenvectors=False,
        )
        w = self.omega_rad_s = float(np.sqrt(mode[0]))
        self._c = (2 * damping / (11 * w)) * (10 * w * w * self._m + k)
        self.tools = ()
        self.potential_n_mm = 0.0
        self.total_n_mm = 0.0
        self._dt = None
        self._operator = None

    def _inertia(self, dt):
        if dt != self._dt:
            self._operator = (self._m / dt + self._c) / dt
            self._dt = dt
        return self._operator

    def _finish(self, x, tools, dt, applied, iterations, values):
        _, _, energy, g, j, loads, r = values
        delta = x - self.x
        velocity = delta / dt if dt else np.zeros_like(x)
        kinetic = 0.5 * float(np.sum(self.mass * velocity**2))
        visc = (
            dt * float(velocity.ravel() @ (self._c @ velocity.ravel())) if dt else 0.0
        )
        potential = energy + sum(c.energy_n_mm for c in loads)
        ext = float(np.sum(applied * delta))
        diss = error = 0.0
        if dt:
            # Signed force on tool * tool travel is work leaving the tissue.
            # A new tool must start clear at its old position.
            travel = 0.0
            if self.tools:
                if len(self.tools) != len(tools) or any(
                    a.tube_end != b.tube_end
                    for a, b in zip(self.tools, tools, strict=True)
                ):
                    raise ValueError("Keep every tool on the same trajectory")
                travel = sum(
                    float(load.force_n @ (t.point - a.point))
                    for a, t, load in zip(self.tools, tools, loads, strict=True)
                )
            ext -= travel
            virtual = float(np.sum(g * delta)) - travel
            dv = velocity - self.velocity
            diss = (
                0.5 * float(np.sum(self.mass * dv**2))
                + virtual
                - (potential - self.potential_n_mm)
            )
            error = ext - (kinetic + potential - self.total_n_mm) - diss - visc
        return Trial(
            x,
            velocity,
            tools,
            loads,
            iterations,
            j,
            r,
            energy,
            potential,
            kinetic + potential,
            ext,
            visc,
            diss,
            error,
        )

    def solve(self, tools, *, dt=None, applied_n=None, initial=None):
        """Minimize elastic and contact energy, optionally by backward Euler."""
        s = self.solid
        free = s.free
        tools = tuple(tools)
        force = (
            np.zeros_like(self.x) if applied_n is None else np.asarray(applied_n, float)
        )
        if (
            force.shape != self.x.shape
            or np.any(force[s.fixed])
            or not np.isfinite(force).all()
            or dt is not None
            and not 0.0 < dt <= 0.002
        ):
            raise ValueError("Invalid free nodal load or time step")
        extra = None
        rhs = force
        if dt:
            extra = self._inertia(dt)
            rhs = force + self.mass * self.velocity / dt

        def state(x, tangent):
            internal, g, j = s.energy(x)
            loads = [self.skin.contact(x, t, tangent) for t in tools]
            energy = internal
            for c in loads:
                energy += c.energy_n_mm
                g += c.gradient
            delta = (x - self.x).ravel()
            energy -= rhs.ravel() @ delta
            residual = (g - rhs).ravel()
            if extra is not None:
                dyn = extra @ delta
                residual += dyn
                energy += 0.5 * (dyn @ delta)
            res = residual[free]
            return energy, res, internal, g, j, loads, float(np.linalg.norm(res))

        x = self.x.copy() if initial is None else np.asarray(initial, float).copy()
        if x.shape != s.points.shape or not np.array_equal(
            x[s.fixed], s.points[s.fixed]
        ):
            raise ValueError("Invalid trial support")
        for it in range(48):
            values = state(x, True)
            energy, r, _, _, _, loads, norm = values
            if norm < 1.0e-11:
                return self._finish(x, tools, dt, force, it, values)
            h = s.tangent(x)
            if extra is not None:
                h += extra
            for c in loads:
                if c.tangent is not None:
                    h += c.tangent
            direction = descent(h[free, :][:, free].tocsc(), -r)
            slope = float(direction @ r)
            step = np.zeros_like(x)
            step.ravel()[free] = direction
            for j in range(24):
                scale = 2.0 ** (-j)
                y = x + scale * step
                try:
                    trial = state(y, False)
                except ValueError:
                    continue
                drop = trial[0] - energy
                if drop <= 1.0e-4 * scale * slope or (
                    abs(drop) < 2.0e-13 and trial[-1] < norm
                ):
                    x = y
                    break
            else:
                raise ArithmeticError("Contact line search failed")
        raise ArithmeticError(f"Contact iterations exhausted ({norm:.3g} N)")

    def accept(self, trial):
        self.x, self.velocity = trial.x, trial.velocity
        self.tools = trial.tools
        self.total_n_mm = trial.total_n_mm
        self.potential_n_mm = trial.potential_n_mm
        self.peak_mm = max(
            self.peak_mm, float(np.linalg.norm(self.x - self.rest, axis=1).max())
        )
