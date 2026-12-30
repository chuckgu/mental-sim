"""Decay of a Lamb–Oseen vortex advanced by the complete submerged flow solver."""

import numpy as np
from scipy.optimize import brentq

from drillbench.studio.current import Chamber, Boundary
from drillbench.studio.momentum import Momentum
from drillbench.studio.saline import NU

EMPTY = Boundary(tip=(0.0, 0.0, 17.0), irrigation=0.0)
# Maximum of [1 - exp(-q)] / sqrt(q) at q = r² / a².
Q = brentq(lambda q: np.exp(q) - 1 - 2 * q, 0.1, 3.0)


def initial(box, a, speed):
    x, y, _ = box.xyz
    h = box.pitch
    gamma_over_tau = speed * a * np.sqrt(Q) / (-np.expm1(-Q))

    def omega(x, y):
        r2 = x * x + y * y
        r = np.sqrt(r2)
        # Join smoothly to rest before the four outer walls. Leave the
        # analytic core and the annulus where it is measured unmodified.
        q = np.clip((r - 5.5) / 2.0, 0.0, 1.0)
        taper = 1.0 - q * q * (3.0 - 2.0 * q)
        return (
            gamma_over_tau * taper * (-np.expm1(-r2 / a**2)) / np.maximum(r2, 1.0e-30)
        )

    faces = np.zeros((*box.shape, 3), np.float32)
    faces[:, :, 1:-1, 0] = -y * omega(x + h * 0.5, y)
    faces[:, :, 1:-1, 1] = x * omega(x, y + h * 0.5)
    return faces


def vortex(cls=Momentum, n=3, a=2.0, speed=400.0, dt=0.001, **kw):
    box = Chamber(1 / n)
    flow = cls(box, **kw)
    flow.update(None, EMPTY, dt=dt, reset=True)
    flow.star.assign(initial(box, a, speed))
    flow._balance(EMPTY, True, None)
    # Start the transport history from the initial solenoidal field.
    flow.star.assign(flow.face)
    x, y, _ = box.xyz
    radial = np.hypot(x[:, :, 0], y[:, :, 0])
    inside = radial < 2 * a
    z = box.shape[2] // 2

    def peak():
        v = flow.velocity.numpy()[:, :, z, :2]
        return float(np.linalg.norm(v[inside], axis=1).max())

    first = peak()
    div = 0.0
    for _ in range(round(0.020 / dt)):
        flow.update(None, EMPTY, dt=dt)
        div = max(div, flow.peak)
    exact = a / np.sqrt(a * a + 4.0 * NU * 0.020)
    left = peak() / first
    return dict(
        pitch_mm=box.pitch,
        core_mm=a,
        command_mm_s=speed,
        dt_s=dt,
        start_mm_s=first,
        exact=float(exact),
        remaining=left,
        relative_error=float(abs(left / exact - 1.0)),
        effective_nu_ratio=a * a * (left**-2 - 1.0) / (4.0 * NU * 0.020),
        peak_divergence_s=div,
    )


def correlation(a, b):
    x = a.ravel() - a.mean()
    y = b.ravel() - b.mean()
    return float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))


def kinematic(flow, dt):
    if hasattr(flow, "pressure_over_density"):
        p = flow.pressure_over_density()
    else:
        p = flow.phi.numpy().astype(float) * flow.box.pitch / dt
    return p[1:-1, 1:-1, 1:-1]


def sections(flow, p):
    """Momentum flux at each MAC section relative to the imposed inlet flux.

    Compare pressure on the face with the near-inlet pressure, using the
    nearest interior cell at the entrance and centred averages thereafter.
    A pressure datum common to the connected chamber cancels identically.
    """
    h = flow.box.pitch
    planes = round(10.0 / h) + 1
    y, z = (a.ravel()[1:-1] for a in flow.box.xyz[1:])
    u = flow.face.numpy()[:planes, 1:-1, 1:-1, 0].astype(float)
    wy = np.maximum(0.0, 1.0 - np.abs(y + 1.5) / h)
    wz = np.maximum(0.0, 1.0 - np.abs(z - 3.4) / h)
    core = wy @ u @ wz
    forward = np.maximum(u, 0.0) ** 2
    mom = forward.sum(axis=(1, 2))
    total = (u * u).sum(axis=(1, 2))
    pressure = p[:planes].sum(axis=(1, 2))
    face = np.r_[pressure[0], (pressure[:-1] + pressure[1:]) * 0.5]
    balance = (total + face - face[0]) / total[0]
    return core / core[0], mom / mom[0], balance


def jet_window(cls, n, dt=0.001, **options):
    from .momentum import EMPTY as inlet

    flow = cls(Chamber(1 / n), **options)
    stride = round(0.005 / dt)
    stamps = []
    rows = []
    corr = []
    raw_corr = []
    last = raw = None
    for k in range(1, round(0.300 / dt) + 1):
        flow.update(None, inlet, dt=dt)
        if k < round(0.100 / dt) - 1:
            continue
        pressure = kinematic(flow, dt)
        impulse = flow.phi.numpy()[1:-1, 1:-1, 1:-1].astype(float)
        if last is not None:
            corr.append(correlation(last, pressure))
            raw_corr.append(correlation(raw, impulse))
        last, raw = pressure, impulse
        if k % stride == 0:
            stamps.append(round(k * dt * 1000))
            rows.append(sections(flow, pressure))
    core, forward, balance = np.stack(rows, axis=1)
    report = flow.check()
    return dict(
        pitch_mm=flow.box.pitch,
        planes=balance.shape[1],
        dt_s=dt,
        time_ms=stamps,
        min_mean_core=float(core.mean(0).min()),
        min_mean_forward=float(forward.mean(0).min()),
        max_mean_forward=float(forward.mean(0).max()),
        instantaneous_forward=[float(forward.min()), float(forward.max())],
        min_balance=float(balance.min()),
        max_balance=float(balance.max()),
        section_mean_core=core.mean(0).tolist(),
        section_mean_forward=forward.mean(0).tolist(),
        section_balance_min=balance.min(0).tolist(),
        section_balance_max=balance.max(0).tolist(),
        frame_balance_min=balance.min(1).tolist(),
        frame_balance_max=balance.max(1).tolist(),
        consecutive_pairs=len(corr),
        min_correlation=min(corr),
        min_raw_correlation=min(raw_corr),
        leak=report.wall_leak,
        flux_error=report.relative,
    )


def switch(n, **options):
    from drillbench.studio.reflection import Reflected
    from dataclasses import replace
    from .momentum import EMPTY as inlet

    flow = Reflected(Chamber(1 / n), **options)
    off = replace(inlet, mouth=(3.0, 0.0, 0.8))
    on = replace(off, suction=120.0)
    for _ in range(200):
        flow.update(None, off)
    previous = kinematic(flow, 0.001)
    raw = flow.phi.numpy()[1:-1, 1:-1, 1:-1].astype(float)
    rows = []
    for ms in range(1, 41):
        flow.update(None, on)
        p = kinematic(flow, 0.001)
        q = flow.phi.numpy()[1:-1, 1:-1, 1:-1].astype(float)
        if ms in (1, 2, 3, 5, 10, 20, 40):
            fluid = flow.kind.numpy()[1:-1, 1:-1, 1:-1] == 0
            rows.append(
                dict(
                    ms=ms,
                    theta=flow.theta,
                    correlation=correlation(previous[fluid], p[fluid]),
                    raw_correlation=correlation(raw[fluid], q[fluid]),
                )
            )
        previous, raw = p, q
    return rows


def report():
    from drillbench.engine import wp
    from drillbench.studio.reflection import Reflected

    wp.init()
    rotations = []
    jets = []
    for name, cls, options in (
        ("first", Momentum, {}),
        ("undamped", Reflected, dict(damping=1.0, reset_impulse=False)),
        ("damped", Reflected, {}),
    ):
        for n in (3, 6):
            for a, speed in ((2, 400), (2, 100), (1, 400)):
                for dt in [0.001, 0.00025] if (a, speed) == (2, 400) else [0.001]:
                    rotations.append(
                        dict(mode=name, **vortex(cls, n, a, speed, dt, **options))
                    )
            for dt in [0.001, 0.0005] if name == "damped" else [0.001]:
                jets.append(dict(mode=name, **jet_window(cls, n, dt=dt, **options)))
    return dict(
        device=wp.get_device().name,
        warp=wp.__version__,
        rotations=rotations,
        jets=jets,
        switch=dict(
            undamped=switch(3, damping=1.0, reset_impulse=False),
            damped=switch(3, reset_impulse=False),
            reset=switch(3),
        ),
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    if path.exists():
        p.error("Output already exists")
    data = report()
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")
