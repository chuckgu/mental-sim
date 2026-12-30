"""Internal gravity mode of a fluid column with a suspended lower layer."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from drillbench.studio.capacity import Packing
from drillbench.studio.cloud import Source, MINERAL, ASPIRATED
from drillbench.studio.current import Chamber
from drillbench.studio.cut import GRAIN_KG_M3
from drillbench.studio.mixture import Mixture
from drillbench.studio.particles import Particles
from drillbench.studio.saline import GRAVITY, RHO
from drillbench.studio.suspension import EXPONENT
from .vortex import EMPTY


def mode(t, signal):
    # Estimate frequency from data alone, without a theoretical prior or
    # known initial velocity. Remove the static part and fit in time.
    y = signal - signal.mean()
    omega = 2 * np.pi * np.fft.rfftfreq(8192, t[1] - t[0])
    peak = omega[np.argmax(abs(np.fft.rfft(y, 8192)))]

    def residual(x):
        w, gamma = x[:2]
        phase = w * t
        if len(x) == 3:
            phase = phase + 0.5 * x[2] * t * t
        envelope = np.exp(-gamma * t)
        design = np.stack(
            (np.ones_like(t), envelope * np.cos(phase), envelope * np.sin(phase)),
            axis=1,
        )
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        return design @ coef - y

    fit = least_squares(
        residual, (peak, 0.0), bounds=([0.0, -2.0], [np.pi / (t[1] - t[0]), np.inf])
    )
    # Keep the constant-frequency solution as primary. A second estimate
    # checks sensitivity to a slow frequency drift as the interface mixes.
    drift = least_squares(residual, (*fit.x, 0.0))
    if not fit.success or not drift.success:
        raise ValueError("Wave fit did not converge")

    def err(r):
        return float(np.linalg.norm(r.fun) / np.linalg.norm(y))

    return tuple(map(float, fit.x)), err(fit), tuple(map(float, drift.x)), err(drift)


def wave(fraction, n=3, *, duration=3.0, diameter=0.015):
    box = Chamber(1 / n)
    flow = Mixture(box)
    length = -2.0 * box.lower[0]
    height = -box.lower[2]
    k = np.pi / length
    h = box.pitch
    # No cutter, open mouth, inlet flux or gravity on the reference liquid.
    flow.update(None, EMPTY)
    x, y, z = (v[1:-1, 1:-1, 1:-1] for v in np.broadcast_arrays(*box.xyz))
    # Stratified cubature avoids coherent centre-to-centre jumps in the
    # density field as the lower stratum moves across liquid cells.
    x, y, z = np.broadcast_arrays(x[..., None], y[..., None], z[..., None])
    # Subdivide in the x-z plane of the interfacial wave. Integrate the
    # partially filled top stratum at its centroid.
    samples = 4
    dx, dz = (np.indices((samples, samples)).reshape(2, -1) + 0.5) / samples - 0.5
    x, y, z = np.broadcast_arrays(x + dx * h, y, z + dz * h)
    ds = h / samples
    surface = 0.8 * np.cos(k * (x - box.lower[0]))
    depth = np.clip(surface - z + 0.5 * ds, 0.0, ds)
    active = depth > 1.0e-9
    pos = np.column_stack([a[active] for a in (x, y, z - 0.5 * ds + 0.5 * depth)])
    count = len(pos)
    volume = depth[active] * fraction * h * ds
    src = Source(
        np.zeros(count),
        pos,
        np.zeros_like(pos),
        np.full(count, diameter),
        np.full(count, GRAIN_KG_M3),
        volume,
        np.full(count, MINERAL),
    )
    cloud = Particles(flow, src)
    cloud.status.zero_()
    cloud.end = count
    packing = Packing(cloud, exponent=EXPONENT)
    flow.bind(packing.concentration)
    packing.enforce(flow.kind)
    period = []
    profile = []
    dt = 0.001
    div = 0.0
    for step in range(round(duration / dt) + 1):
        if step:
            flow.update(None, EMPTY, dt=dt)
            cloud.advance((step - 1) * dt, step * dt, dt)
            packing.enforce(flow.kind)
            div = max(div, flow.peak)
        if step % 10 == 0:
            p = cloud.position.numpy().astype(float)
            amplitude = (
                2.0
                * height
                * np.sum(volume * np.cos(k * (p[:, 0] - box.lower[0])))
                / volume.sum()
            )
            period.append(step * dt)
            profile.append(float(amplitude))
    result = packing.report()
    status = cloud.status.numpy()
    lost = volume[status >= ASPIRATED].sum()
    if cloud.counter.numpy()[0] or flow.check().wall_leak or lost:
        raise RuntimeError("Mass escaped from the closed box")
    (measured, decay), constant_error, (initial, gamma, chirp), error = mode(
        np.array(period), np.array(profile)
    )
    rho = RHO + (GRAIN_KG_M3 - RHO) * fraction
    theory = np.sqrt(GRAVITY * k * (rho - RHO) * np.tanh(k * height) / (rho + RHO))
    return dict(
        pitch_mm=h,
        concentration=fraction,
        diameter_mm=diameter,
        duration_s=duration,
        dt_s=dt,
        count=count,
        reference_rad_s=float(theory),
        observed_rad_s=measured,
        damping_s=decay,
        corrected_rad_s=measured + decay,
        relative_error=float(abs((measured + decay) / theory - 1.0)),
        uncorrected_relative=float(abs(measured / theory - 1.0)),
        stationary_fit_residual=constant_error,
        quadrature_xz=samples,
        launch_rad_s=initial,
        launch_damping_s=gamma,
        drift_rad_s2=chirp,
        launch_corrected_rad_s=initial + gamma,
        launch_relative_error=float(abs((initial + gamma) / theory - 1.0)),
        fit_residual=error,
        mass_error=float(lost / volume.sum()),
        peak_divergence_s=div,
        moved_over_initial=float(result["displaced_mm3"] / volume.sum()),
        sample_s=0.01,
        amplitude_mm=profile,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Output already exists")
    rows = []
    for c in (0.1, 0.25):
        row = wave(c)
        print({k: v for k, v in row.items() if k != "amplitude_mm"}, flush=True)
        rows.append(row)
    with a.out.open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
        f.write("\n")
