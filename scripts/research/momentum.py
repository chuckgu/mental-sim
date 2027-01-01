"""Independent inlet-normal jet and transient planar-flow measurements."""

from dataclasses import asdict
import numpy as np
from drillbench.studio.saline import NU, pump_ml_min
from drillbench.studio.lamina import RADIUS
from drillbench.engine import wp
from drillbench.studio.current import Chamber, Fluid, Boundary, WALL
from drillbench.studio.momentum import Momentum, _diffuse

# During the test the entire cutter is above the top face.
EMPTY = Boundary(tip=(0.0, 0.0, 17.0))
STATIONS = (2.0, 5.0, 8.0, 10.0, 10.4)


def jet(flow):
    h = flow.box.pitch
    y, z = (a.ravel()[1:-1] for a in flow.box.xyz[1:])
    # Integrate outgoing axial momentum over the entire forward half-flow.
    u = flow.face.numpy()[:, 1:-1, 1:-1, 0].astype(np.float64)
    wy = np.maximum(0.0, 1.0 - np.abs(y + 1.5) / h)
    wz = np.maximum(0.0, 1.0 - np.abs(z - 3.4) / h)
    centre = wy @ u @ wz
    forward = np.maximum(u, 0.0)
    momentum = np.sum(forward**2, axis=(1, 2))
    x = np.arange(len(centre)) * h
    velocity = centre / centre[0]
    flux = momentum / momentum[0]
    inside = (x >= 0) & (x <= 10.0)
    return dict(
        pitch_mm=h,
        inlet_mm_s=float(centre[0]),
        re=float(centre[0] * 2.6 / NU),
        centre=np.interp(STATIONS, x, velocity).tolist(),
        normal_momentum=np.interp(STATIONS, x, flux).tolist(),
        min_core=float(velocity[inside].min()),
        min_momentum=float(flux[inside].min()),
        max_momentum=float(flux[inside].max()),
        continuity=asdict(flow.check()),
    )


def transient(z, g, width, t):
    """Step pressure gradient g (force per mass) between stationary walls."""
    # Expand the steady parabola in odd sine modes to enforce initial rest.
    k = np.arange(1, 128, 2) * np.pi / width
    mode = 4 * g / (NU * width * k**3) * np.exp(-NU * t * k**2)
    return g * z * (width - z) / (2 * NU) - np.sin(z[:, None] * k) @ mode


@wp.kernel
def _plane_step(
    kind: wp.array3d(dtype=int),
    old: wp.array3d(dtype=wp.vec3),
    updated: wp.array3d(dtype=wp.vec3),
    alpha: float,
    impulse: float,
):
    # A developed unidirectional plane flow has zero advection and divergence.
    # Tile the neighbouring x,y values from the same homogeneous plane.
    i, j, level = wp.tid()
    z = level + 1
    speed = _diffuse(kind, old, wp.vec3i(1, 1, z), 0, alpha)
    updated[i, j, z] = wp.vec3(speed + impulse, 0.0, 0.0)


def plates(n=12, *, device=None):
    dt = 0.0005
    width = 2.0
    h = width / n
    g = 8.0
    alpha = NU * dt / h**2
    if alpha > 0.12 or n < 3:
        raise ValueError("Unsupported plate grid")
    shape = (4, 4, n + 2)
    cells = np.zeros(shape, dtype=np.int32)
    cells[:, :, (0, -1)] = WALL
    kind = wp.array(cells, dtype=int, device=device)
    u = wp.zeros(shape, dtype=wp.vec3, device=device)
    v = wp.zeros_like(u)
    rows = []
    z = h * (np.arange(n) + 0.5)
    for i in range(1, 5001):
        wp.launch(
            _plane_step,
            (4, 4, n),
            inputs=[kind, u, v, alpha, g * dt],
            device=device,
            record_tape=False,
        )
        u, v = v, u
        if i in (800, 5000):
            speed = u.numpy()[1, 1, 1:-1, 0].astype(float)
            expected = transient(z, g, width, i * dt)
            rows.append(
                dict(
                    t_s=i * dt,
                    cells=n,
                    pitch_mm=h,
                    step_s=dt,
                    speed_mm_s=speed.tolist(),
                    expected_mm_s=expected.tolist(),
                    max_relative=float(abs(speed - expected).max() / expected.max()),
                    flow_relative=float(abs(speed.sum() / expected.sum() - 1)),
                )
            )
    return rows


def checks(n, dt=0.001, *, device=None):
    box = Chamber(1 / n)
    b = Fluid(box, device=device)
    b.update(None, EMPTY, reset=True)
    f = Momentum(box, device=device)
    times = {round(t / dt) for t in (0.025, 0.05, 0.10, 0.20, 0.40, 0.60)}
    history = []
    for i in range(1, max(times) + 1):
        f.update(None, EMPTY, dt=dt)
        if i in times:
            history.append(dict(time_s=i * dt, **jet(f)))
    return dict(steady=jet(b), step_s=dt, history=history)


def spin_down(n, rpm, *, device=None):
    """No external flow. Measure a finite annulus near the rotor shoulder."""
    b = Chamber(1 / n)
    f = Momentum(b, device=device)
    x, y, z = b.xyz
    solid = np.broadcast_to(z < 0.0, b.shape).copy()
    on = Boundary(rpm=rpm, irrigation=0.0)
    off = Boundary(irrigation=0.0)
    plane = z.ravel() + 0.5 * b.pitch
    k = int(np.argmin(abs(plane - on.tip[2] - RADIUS)))
    aperture = np.hypot(x, y)[:, :, 0] <= RADIUS
    records = []
    for i in range(1, 221):
        f.update(solid if i == 1 else None, on if i <= 120 else off)
        if i in (20, 60, 120, 121, 135, 160, 220):
            u = f.velocity.numpy().astype(np.float64)
            v = f.face.numpy()[:, :, k, 2].astype(np.float64)
            q = -v * b.pitch**2 * 0.06
            records.append(
                dict(
                    time_s=i * 1e-3,
                    drive=i <= 120,
                    down_ml_min=float(q[aperture].sum()),
                    net_plane_ml_min=float(q.sum()),
                    swirl_mm5_s=float(
                        ((x * u[..., 1] - y * u[..., 0]) * b.pitch**3).sum()
                    ),
                    rms_mm_s=float(
                        np.sqrt(np.mean(np.sum(u * u, axis=-1)[f.kind.numpy() == 0]))
                    ),
                    max_divergence_s=f.peak,
                )
            )
    return dict(
        pitch_mm=b.pitch,
        rpm=rpm,
        unbounded_ml_min=pump_ml_min(rpm, RADIUS),
        section_z_mm=float(plane[k]),
        history=records,
    )


def main():
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    if path.exists():
        p.error("Output exists")
    output = dict(
        positions_mm=STATIONS,
        device=wp.get_device().name,
        warp=wp.__version__,
        jets=[checks(n, dt) for n in (3, 6) for dt in (0.001, 0.0005)],
        plates=plates(12) + plates(24),
        spin=[spin_down(n, rpm) for n in (3, 6) for rpm in (40000.0, 80000.0)],
    )
    with path.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    for record in output["jets"]:
        for r in record["history"]:
            if r["time_s"] >= 0.1 and (
                r["min_core"] < 0.9
                or r["min_momentum"] < 0.9
                or r["max_momentum"] > 1.1
            ):
                raise RuntimeError("Jet outside tolerance")
    if max(max(r["max_relative"], r["flow_relative"]) for r in output["plates"]) > 0.05:
        raise RuntimeError("Planar flow outside tolerance")


if __name__ == "__main__":
    main()
