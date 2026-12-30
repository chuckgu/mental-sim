"""Independent upward traction experiments, with no indenter or rim force."""

from argparse import ArgumentParser
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from drillbench.studio.mouth_patch import Aperture, quads

from .indentation import Elastic, Fixture, Support, bricks, orient
from .newton_vbd import Protocol, _build
from .tissue_mesh import _digest, load


def half_space_mm(a_mm, pressure_kpa, material):
    """Boussinesq surface kernel integrated over a uniformly loaded disk."""
    if not (math.isfinite(a_mm + pressure_kpa) and a_mm > 0 and pressure_kpa >= 0):
        raise ValueError("Invalid disk pressure")
    return 2 * (1 - material.nu**2) * a_mm * pressure_kpa / material.kpa


@dataclass
class Footprint:
    weights: np.ndarray
    area_mm2: float
    rim: np.ndarray
    interpolation: np.ndarray
    origin_mm: float

    def rise(self, points_mm):
        z = points_mm[self.rim, 2]
        return float(np.max(np.sum(z * self.interpolation, axis=1)) - self.origin_mm)


def footprint(m, n):
    weights = np.pad(m.weights.mean(axis=0), (0, n - m.weights.shape[1]))
    fraction = float(weights.sum())
    if not 0 < fraction <= 1 + 1.0e-12:
        raise ValueError("Invalid support fraction")
    valid = np.isfinite(m.z.ravel())
    return Footprint(
        weights / fraction,
        m.area_mm2 * min(fraction, 1.0),
        m.ids[valid],
        m.interp[valid],
        float(m.z.max()),
    )


def slab(n):
    # Graded exterior, uniform in a neighbourhood of the load.
    if not isinstance(n, int) or n < 2:
        raise ValueError("Invalid disk resolution")
    h = 0.7 / n
    r = [h * i for i in range(n + 2)]
    while r[-1] + 2.0 * h < 8.4:
        h *= 1.5
        r.append(r[-1] + h)
    r.append(8.4)
    axis = np.r_[-np.asarray(r[:0:-1]), r]
    p = np.stack(np.meshgrid(axis, axis, -np.asarray(r[::-1]), indexing="ij"), axis=-1)
    nodes = np.arange(p.size // 3).reshape(p.shape[:3])
    p = p.reshape(-1, 3)
    cells = orient(p, bricks(nodes))
    f = Fixture(p, cells, p[:, 2] == -8.4)
    a = Aperture(p, quads(nodes[:, :, -1]), 0.7, 0.9, sectors=128, rings=32)
    return f, footprint(a, len(p))


def export(directory):
    from drillbench.studio.mouth_patch import above
    from drillbench.studio.tissue_fixture import NAMES, specimen
    from .tissue_mesh import export as save

    directory.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        p = specimen(name)
        path = directory / f"{name}.npz"
        digest = save(p, path)
        mesh, _ = load(path)
        weights = footprint(above(p), len(mesh.points_mm))
        data = dict(**asdict(weights), mesh=digest)
        np.savez_compressed(
            directory / f"{name}-mouth.npz", **data, digest=_digest(data)
        )


def read(directory, name):
    mesh, digest = load(directory / f"{name}.npz")
    with np.load(directory / f"{name}-mouth.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files if k != "digest"}
        if _digest(data) != str(f["digest"]) or str(data.pop("mesh")) != digest:
            raise ValueError("Mismatching traction mesh")
    for k in ("area_mm2", "origin_mm"):
        data[k] = float(data[k])
    return mesh, Footprint(**data)


def loads():
    # Multiple loads span small deflections of both compliant and stiff fixtures.
    return dict(
        dura=(0.25, 0.5, 1.0, 2.0),
        nerve=(0.25, 0.5, 1.0),
        ligament=(0.25, 0.5, 1.0, 2.0),
        muscle=(0.25, 0.5, 1.0, 4.0, 8.0, 12.0),
    )


def pressure_vbd():
    import newton as nt

    class PressureVBD(nt.solvers.SolverVBD):
        """No active contact. Use x + v dt as the iteration guess.

        Newton 1.9.0 sets both the inertial target and initial displacement
        by free flight. Keep the target (including the full external force).
        Only the initial iterate is changed here. CPU only.
        """

        def _initialize_particles(self, state_in, state_out, contacts, dt):
            super()._initialize_particles(state_in, state_out, contacts, dt)
            if self.rigid_soft_enable_dat or self.particle_enable_self_contact:
                raise RuntimeError("Traction setup requires an unconstrained surface")
            step_start = self.pos_prev_collision_detection.numpy()
            displacement = state_in.particle_qd.numpy() * dt
            self.particle_displacements.assign(displacement)
            state_in.particle_q.assign(step_start + displacement)

    return PressureVBD


def press(mesh, area, force_mn, *, slab_case=False, dt_ms=2.0, predictor="velocity"):
    # Keep a kinematic sphere outside the field so each trial uses the same
    # solver and collision configuration as the indentation comparison.
    if predictor not in ("velocity", "free"):
        raise ValueError("Unknown initial guess")
    material = Elastic()
    p = Protocol(
        depth_mm=1.0,
        hold_ms=200.0 if slab_case else (400.0 if predictor == "free" else 1000.0),
        window_ms=100.0 if slab_case else 200.0,
        dt_ms=dt_ms,
    )
    factory = None if predictor == "free" else pressure_vbd()
    model, col, solver, c, _, _ = _build(mesh, material, p, "cpu", solver_type=factory)
    max_free = float(
        (p.dt_ms * 0.001) ** 2
        * force_mn
        * np.max(area.weights * model.particle_inv_mass.numpy())
    )
    a, b = model.state(), model.state()
    for state in (a, b):
        state.body_q.assign(np.array([[0, 0, 0.05, 0, 0, 0, 1]], np.float32))
    base = a.particle_q.numpy().copy().astype(float)
    support = Support(base, mesh.cells, mesh.fixed, material)
    f = np.zeros_like(base, np.float32)
    k = int(np.argmin(np.linalg.norm(base, axis=1)))
    trajectory = []
    digest = hashlib.sha256()
    elapsed = 0.0
    for j, ratio in enumerate(p.path):
        t = perf_counter()
        f[:, 2] = ratio * force_mn * 0.001 * area.weights
        a.clear_forces()
        a.particle_f.assign(f)
        col.collide(a, c)
        solver.step(a, b, None, c, p.dt_ms * 0.001)
        a, b = b, a
        q = a.particle_q.numpy().copy()
        elapsed += perf_counter() - t if j else 0.0
        if c.soft_contact_count.numpy()[0] or not np.array_equal(
            q[mesh.fixed], base[mesh.fixed]
        ):
            raise RuntimeError("Unexpected contact or displacement at a clamp")
        digest.update(q)
        disp = (q - base) * 1000
        force = -float(support.force(q)[2]) * 1000.0
        trajectory.append(
            [
                ratio * force_mn,
                force,
                float(area.weights @ disp[:, 2]),
                area.rise(q * 1000.0),
                disp[k, 2],
            ]
        )
    values = np.array(trajectory)
    last = values[p.first :]
    jmin = support.min_j(q)
    if not np.isfinite(values).all() or jmin <= 0.0:
        raise RuntimeError("Invalid traction state")
    out = dict(
        applied_mn=force_mn,
        predictor=predictor,
        free_step_mm=max_free,
        duration_ms=p.ramp_ms + p.hold_ms,
        support_error_pct=float(100 * (last[:, 1].mean() / force_mn - 1)),
        balanced=bool(
            abs(last[:, 1].mean() / force_mn - 1) <= 0.05
            and last[:, 1].std() / force_mn <= 0.1
        ),
        area_mm2=area.area_mm2,
        pressure_kpa=force_mn / area.area_mm2,
        nodes=len(base),
        mean_support_mn=float(last[:, 1].mean()),
        sd_support_mn=float(last[:, 1].std()),
        mean_lift_mm=float(last[:, 2].mean()),
        mean_rim_mm=float(last[:, 3].mean()),
        min_j_end=jmin,
        wall_ms=1000 * elapsed / (len(p.path) - 1),
        digest=digest.hexdigest(),
        dt_ms=dt_ms,
    )
    if slab_case:
        analytic = half_space_mm(0.7, out["pressure_kpa"], material)
        centre = float(last[:, 4].mean())
        out.update(
            analytic_mm=analytic,
            centre_mm=centre,
            relative_pct=100 * (centre / analytic - 1),
        )
    return out, values, disp


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument(
        "--case", choices=(*loads(), "slab3", "slab5", "slab7", "mesh"), required=True
    )
    cli.add_argument("--dt", type=float, choices=(1.0, 2.0), default=2.0)
    cli.add_argument("--predictor", choices=("free", "velocity"), default="velocity")
    args = cli.parse_args()
    name = args.case
    path = args.directory
    if name == "mesh":
        export(path)
        return
    is_block = name.startswith("slab")
    if is_block:
        mesh, foot = slab(int(name[4:]))
        forces = [foot.area_mm2]
    else:
        mesh, foot = read(path, name)
        forces = loads()[name]
    for i, force in enumerate(forces):
        r, h, d = press(
            mesh,
            foot,
            force,
            slab_case=is_block,
            dt_ms=args.dt,
            predictor=args.predictor,
        )
        out = path / f"{args.predictor}-{name}-{int(args.dt)}-{i}"
        np.savez_compressed(out.with_suffix(".npz"), history=h, end_mm=d)
        out.with_suffix(".json").write_text(
            json.dumps(r, indent=2, allow_nan=False) + "\n"
        )
        print(name, i, r, flush=True)


if __name__ == "__main__":
    main()
