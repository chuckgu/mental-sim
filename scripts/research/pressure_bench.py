"""Analytic circuit controls and a variable-throughput MAC regression.

Includes the unsteady momentum storage term. The nonzero inlet destroys
axisymmetry, so the quiescent vortex solution is a comparison, not a new
closed-form solution for the combined problem.
"""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
import math
import numpy as np

from drillbench.studio.current import Chamber
from drillbench.studio.hydraulics import Circuit, Supply, head_mmhg
from drillbench.studio.pressure_flow import PressureFlow, controlled, ENGINE
from drillbench.studio.saline import NU
from .vortex import EMPTY, initial, kinematic, correlation, sections

DT = 0.001


def reference():
    c = Circuit()
    steady = []
    for pv in (None, 0.0, -20.0, -40.0, -80.0, -120.0):
        r = c.steady(Supply(vacuum_mmhg=pv))
        steady.append(dict(vacuum_mmhg=pv, **asdict(r)))
    transients = []
    for cap in (0.03, 0.1, 0.3):
        m = Circuit(compliance=cap)
        p0 = p = m.steady(Supply(vacuum_mmhg=-80.0)).pressure_mmhg
        eq = m.steady(Supply()).pressure_mmhg
        tau = 60.0 * cap / (1 / m.r_in + 1 / m.r_out)
        net = maxerror = 0.0
        for k in range(1, 1001):
            r = m.step(p, DT, Supply())
            p = r.pressure_mmhg
            exact = eq + (p0 - eq) * math.exp(-k * DT / tau)
            maxerror = max(maxerror, abs(exact - p))
            net += DT * (r.inlet - r.outlet) / 60.0
        transients.append(
            dict(
                compliance=cap,
                tau_s=tau,
                at_1s_mmhg=p,
                peak_error_mmhg=maxerror,
                residual_ml=net - cap * (p - p0),
            )
        )
    return dict(
        circuit=asdict(c),
        head_50cm_mmhg=head_mmhg(50.0),
        pump_counterfactual_mmhg=30 * c.r_out / (c.r_out + c.r_in),
        drop_mmhg={str(q): c.tube.drop(q) for q in (60, 120, 200, 300)},
        steady=steady,
        seal_mn=c.steady(Supply(vacuum_mmhg=-80), open_fraction=0.0).seal_mn,
        transients=transients,
    )


def wave(k, dt):
    return 170.0 * (1.0 + 0.05 * math.sin(math.tau * k * dt / 0.1))


def jet(n, dt=DT):
    f = PressureFlow(Chamber(1 / n))
    f.geometry(None, EMPTY)
    last = None
    corr = []
    rows = []
    flux_error = 0.0
    for k in range(1, round(0.3 / dt) + 1):
        f.advance(controlled(wave(k, dt), dt))
        flux_error = max(flux_error, f.flux_error)
        if k < round(0.100 / dt) - 1:
            continue
        p = kinematic(f, dt)
        if last is not None:
            corr.append(correlation(last, p))
        last = p
        if k % round(0.005 / dt):
            continue
        u, m, pressure = sections(f, p)
        # At any section the integral of axial velocity equals the
        # prescribed inlet flow. d/dt of that volume integral matters.
        h = f.box.pitch
        face = f.face.numpy()[0, 1:-1, 1:-1, 0].astype(float)
        change = (wave(k, dt) - wave(k - 1, dt)) * 1000.0 / 60.0 / dt
        accel = np.arange(len(u)) * h * change / (h * h * np.sum(face * face))
        rows.append((u, m, pressure, pressure + accel))
    core, forward, raw, total = np.stack(rows, axis=1)
    return dict(
        n=n,
        dt_s=dt,
        min_core=float(core.mean(0).min()),
        min_forward=float(forward.mean(0).min()),
        max_forward=float(forward.mean(0).max()),
        min_balance=float(total.min()),
        max_balance=float(total.max()),
        raw_range=[float(raw.min()), float(raw.max())],
        min_pressure_corr=min(corr),
        samples=len(rows),
        planes=len(u),
        skip=f.skipped,
        steps=f.steps,
        skip_fraction=f.skip_fraction,
        flux_error=flux_error,
        leak=f.leak(),
    )


def driven_vortex(n, dt=DT):
    f = PressureFlow(Chamber(1 / n))
    f.geometry(None, EMPTY)
    f.advance(controlled(wave(0, dt), dt))
    radius = 2.0
    f.star.assign(f.face.numpy() + initial(f.box, radius, 400.0))
    f._project_step()
    f.star.assign(f.face)
    x, y, _ = f.box.xyz
    core = np.hypot(x[:, :, 0], y[:, :, 0]) < 2 * radius

    def peak():
        u = f.velocity.numpy()[:, :, f.box.shape[2] // 2, :2]
        return float(np.linalg.norm(u[core], axis=1).max())

    first = peak()
    for k in range(1, round(0.020 / dt) + 1):
        f.advance(controlled(wave(k, dt), dt))
    left = peak() / first
    quiet = radius / math.sqrt(radius**2 + 4.0 * NU * 0.020)
    return dict(
        n=n,
        dt_s=dt,
        remaining=left,
        quiescent=quiet,
        relative_to_quiescent=left / quiet - 1,
        skip=f.skipped,
        steps=f.steps,
        skip_fraction=f.skip_fraction,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    data = dict(engine=ENGINE, **reference(), jets=[], vortices=[])
    for n, dt in ((3, DT), (6, DT), (6, DT / 2)):
        data["vortices"].append(driven_vortex(n, dt))
        data["jets"].append(jet(n, dt))
        print(data["vortices"][-1], data["jets"][-1], flush=True)
    with args.out.open("x") as fh:
        json.dump(data, fh, allow_nan=False, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
