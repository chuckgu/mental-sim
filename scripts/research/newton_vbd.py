"""Optional SI reference run. Install Newton in its own environment, never in Studio."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .indentation import Elastic, Support, block, bonded_n, hertz_n, reaction


@dataclass(frozen=True)
class Protocol:
    radius_mm: float = 2.0
    depth_mm: float = 0.5
    ramp_ms: float = 100.0
    hold_ms: float = 200.0
    window_ms: float = 100.0
    dt_ms: float = 2.0
    iterations: int = 24
    stiffness_n_m: float = 1000.0
    damping: float = 0.001

    def __post_init__(self):
        if (
            not all(map(math.isfinite, asdict(self).values()))
            or min(
                self.dt_ms,
                self.hold_ms,
                self.ramp_ms,
                self.window_ms,
                self.stiffness_n_m,
                self.radius_mm,
                self.iterations,
            )
            <= 0
            or self.depth_mm < 0
            or not isinstance(self.iterations, int)
            or self.damping < 0
            or self.window_ms > self.hold_ms
        ):
            raise ValueError("Invalid reference setup")
        for t in (self.ramp_ms, self.hold_ms, self.window_ms):
            if abs(round(t / self.dt_ms) * self.dt_ms - t) > 1e-8:
                raise ValueError("Expected full time steps")

    @property
    def path(self):
        n = round((self.ramp_ms + self.hold_ms) / self.dt_ms)
        return self.depth_mm * np.minimum(
            1.0, np.arange(n + 1) * self.dt_ms / self.ramp_ms
        )

    @property
    def first(self):
        return len(self.path) - round(self.window_ms / self.dt_ms)


def compare(a, b):
    def physical(x):
        return {k: v for k, v in x.items() if k != "wall_s"}

    return physical(a) == physical(b)


def _build(mesh, material, p, device, *, solver_type=None):
    import newton as nt
    import warp as wp

    if (nt.__version__, wp.__version__) != ("1.9.0", "1.19.0"):
        raise RuntimeError("The reference protocol pins Newton 1.9.0 with Warp 1.19.0")
    wp.set_device(device)
    builder = nt.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(
        xform=wp.transform(
            wp.vec3(0, 0, 0.001 * mesh.touch_z(p.radius_mm)), wp.quat_identity()
        ),
        is_kinematic=True,
    )
    builder.add_shape_sphere(
        body,
        radius=p.radius_mm * 0.001,
        cfg=builder.ShapeConfig(ke=p.stiffness_n_m, kd=0.0, mu=0.0, density=0.0),
    )
    mu, lam = material.lame_pa
    builder.add_soft_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=0.001,
        vel=wp.vec3(0.0),
        vertices=mesh.points_mm,
        indices=mesh.cells.ravel().tolist(),
        density=mesh.density_kg_m3,
        k_mu=mu,
        k_lambda=lam,
        k_damp=p.damping,
        particle_radius=0.001 * mesh.node_radius_mm,
        add_surface_mesh_edges=False,
    )
    if any(w <= 0 for w in builder.particle_mass):
        raise ValueError("Disconnected mesh")
    for i in np.flatnonzero(mesh.fixed):
        builder.particle_mass[i] = 0.0
    builder.color()
    model = builder.finalize()
    model.soft_contact_ke = p.stiffness_n_m
    model.soft_contact_kd = model.soft_contact_mu = 0.0
    mode = wp.DeterministicMode.RUN_TO_RUN
    limit = 512
    collision = nt.CollisionPipeline(
        model,
        deterministic=mode,
        soft_contact_max=limit,
        soft_contact_gap=0.0002,
        enable_rigid_soft_full_surface_contact=False,
    )
    make_solver = nt.solvers.SolverVBD if solver_type is None else solver_type
    solver = make_solver(
        model,
        iterations=p.iterations,
        deterministic=mode,
        enable_fast_math=False,
        rigid_body_particle_contact_buffer_size=limit,
        particle_enable_tile_solve=device != "cpu",
    )
    contacts = collision.contacts()
    obs = solver.observables(contacts=contacts, kinds={solver.ObservableKind.CONTACT_F})
    return model, collision, solver, contacts, obs, limit


def solve(mesh, p, material, device, *, record=None, order=None):
    """Prescribed smooth tool contact. Return late hold and whole-history diagnostics."""
    model, col, solver, c, obs, limit = _build(mesh, material, p, device)
    a, b = model.state(), model.state()
    ref = a.particle_q.numpy().copy().astype(float)
    check = Support(ref, mesh.cells, mesh.fixed, material)
    z0 = mesh.touch_z(p.radius_mm)
    R = (mesh.node_radius_mm + p.radius_mm) * 0.001
    target = np.argmin(np.linalg.norm(ref - [0, 0, z0 * 0.001], axis=1))
    digest = hashlib.sha256()
    times = []
    late = []
    final_j = None
    last = []
    peak = 0
    for j, depth in enumerate(p.path):
        start = time.perf_counter()
        pose = np.array([[0, 0, (z0 - depth) * 0.001, 0, 0, 0, 1]], np.float32)
        for state in (a, b):
            state.body_q.assign(pose)
        a.clear_forces()
        col.collide(a, c)
        solver.step(a, b, None, c, p.dt_ms * 0.001, observables=obs)
        a, b = b, a
        count = int(c.soft_contact_count.numpy()[0])
        if count >= limit:
            raise RuntimeError("Rigid-soft contact overflow")
        peak = max(peak, count)
        q = a.particle_q.numpy().copy()
        vel = a.particle_qd.numpy().copy()
        forces = obs.contact_f.numpy()[:, :3].copy()
        times.append(time.perf_counter() - start)
        if not np.array_equal(q[mesh.fixed], ref[mesh.fixed]):
            raise RuntimeError("A supported node moved")
        for buf in (q, vel, forces):
            if not np.isfinite(buf).all():
                raise RuntimeError("Non-finite VBD state")
            digest.update(buf)
        if order is not None:
            start_soft = c.rigid_contact_max
            end_soft = start_soft + count
            if np.any(forces[:start_soft]) or np.any(forces[end_soft:]):
                raise ValueError("Unexpected force outside active soft contact records")
            order.update(
                q,
                vel,
                c.soft_contact_particle.numpy()[:count].copy(),
                forces[start_soft:end_soft],
            )
        load = forces.astype(float).sum(axis=0)
        if j == 0:
            raw_zero = float(load[2])
        if j >= p.first or record is not None:
            pos = pose[0, :3].astype(float)
            geom = reaction(q, pos, R, p.stiffness_n_m)
            support = check.force(q)
            row = np.array(
                [
                    load[2],
                    geom[2],
                    support[2],
                    (ref[target, 2] - q[target, 2]) * 1e3,
                    np.linalg.norm(load[:2]),
                    (R - np.linalg.norm(q - pos, axis=1).min()) * 1e3,
                ]
            )
            if j >= p.first:
                late.append(row)
            if record is not None:
                last.append(np.r_[j * p.dt_ms, depth, row])
        if j == round(p.ramp_ms / p.dt_ms) or j == len(p.path) - 1:
            minimum = check.min_j(q)
            final_j = min(minimum, minimum if final_j is None else final_j)
            if final_j <= 0:
                raise RuntimeError("Inverted element in a checked state")
    data = np.array(late)
    if record is not None:
        np.savez_compressed(record, history=np.array(last), xyz_mm=q * 1000.0)
    keys = (
        "load_n",
        "geometric_n",
        "support_n",
        "displacement_mm",
        "side_n",
        "overlap_mm",
    )
    return dict(
        protocol=asdict(p),
        material=asdict(material),
        device=device,
        nodes=len(ref),
        tetrahedra=len(mesh.cells),
        max_contacts=peak,
        digest=digest.hexdigest(),
        mean=dict(zip(keys, data.mean(axis=0).tolist(), strict=True)),
        sd=dict(zip(keys, data.std(axis=0).tolist(), strict=True)),
        max_geometry_gap_n=float(abs(data[:, 0] - data[:, 1]).max()),
        drift_n=float(
            data[len(data) // 2 :, 0].mean() - data[: len(data) // 2, 0].mean()
        )
        if len(data) >= 2
        else 0.0,
        unloaded_n=raw_zero,
        min_j_at_endpoints=final_j,
        wall_s=dict(
            first=times[0],
            mean=float(np.mean(times[1:])),
            median=float(np.median(times[1:])),
            p95=float(np.quantile(times[1:], 0.95)),
        ),
    )


def flat(p, material, device, pitch_mm=0.5, width_mm=10.0, record=None):
    mesh = block(pitch_mm, width_mm)
    row = solve(mesh, p, material, device, record=record)
    row.update(
        width_mm=width_mm,
        pitch_mm=pitch_mm,
        bonded_n=bonded_n(material, p.radius_mm, p.depth_mm, 10.0),
        hertz_n=hertz_n(material, p.radius_mm, p.depth_mm),
        bonded_moved_n=bonded_n(
            material, p.radius_mm, max(0.0, row["mean"]["displacement_mm"]), 10.0
        ),
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--pitch", type=float, default=0.5)
    parser.add_argument("--width", type=float, default=10.0)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--stiffness", type=float, default=1000.0)
    parser.add_argument("--dt", type=float, default=2.0)
    parser.add_argument("--damping", type=float, default=0.001)
    args = parser.parse_args()
    p = Protocol(
        iterations=args.iterations,
        stiffness_n_m=args.stiffness,
        dt_ms=args.dt,
        damping=args.damping,
    )
    row = flat(p, Elastic(), args.device, args.pitch, args.width, args.record)
    args.out.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print(row["digest"][:16], row["mean"], row["sd"]["load_n"], flush=True)


if __name__ == "__main__":
    main()
