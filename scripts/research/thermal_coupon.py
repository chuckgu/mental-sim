"""Independent thermal checks for the submerged-insert extension.

The reference is a separate axisymmetric computation supplied for comparison,
not an observation of clinical outcome. This solver has three spatial axes.
"""

from dataclasses import asdict
import math
from time import perf_counter

import numpy as np
from scipy.special import erfc

from drillbench.studio.thermometry import Tissue, PROPERTIES, Electrode, kinetic
from drillbench.studio.bioheat import Field, disk, surface_conductance

MATERIAL = Tissue.LIGAMENT
DEPTH_MM = (0.30, 0.60, 1.00)
REFERENCE_DEPTHS = {
    0.3: (0.7, 0.8),
    0.6: (1.1, 1.3),
    1.0: (1.5, 1.7),
    2.0: (1.9, 2.2),
    3.0: (2.2, 2.4),
}
REFERENCE_TIMES = {
    3.5: (0.38, 0.57, 1.17),
    7.0: (0.19, 0.30, 0.64),
    14.0: (0.10, 0.16, 0.34),
}


def _steps(time_s, step_s):
    n = round(time_s / step_s)
    if step_s <= 0 or time_s < 0 or not math.isclose(n * step_s, time_s, abs_tol=1e-10):
        raise ValueError("Duration must fit the chosen clock")
    return n


def slab(dx, step_s, *, duration_s=1.0):
    f = Field(np.full((1, 1, round(8 / dx)), MATERIAL), dx)
    p = PROPERTIES[MATERIAL]
    boundary = np.zeros(f.shape)
    boundary[0, 0, 0] = surface_conductance(p.conductivity, dx, np.inf)
    f.boundary(boundary)
    for _ in range(_steps(duration_s, step_s)):
        f.advance(step_s, 0.0, bath_c=77.0)
    z = (np.arange(f.shape[2]) + 0.5) * dx
    truth = erfc(z / (2 * math.sqrt(duration_s * p.diffusivity_mm2_s)))
    actual = (f.temperature.numpy().ravel() - 37.0) / 40.0
    error = abs(actual - truth)
    return dict(
        pitch_mm=dx,
        step_s=step_s,
        duration_s=duration_s,
        max_fraction=float(error.max()),
        max_at_mm=float(z[error.argmax()]),
        energy_relative=f.balance().relative,
        within=bool(error.max() <= 0.02),
    )


def irradiance(x, y, layers, dx, electrode):
    fraction = disk(x, y, dx, electrode.radius_mm)
    # Integrate the exponential over each cell. Retain a fixed total tissue
    # power on the finite coupon, including any exponentially small tail.
    z = -np.diff(np.exp(-np.arange(layers + 1) * dx / electrode.penetration_mm))
    w = fraction[:, :, None] * z
    if w.sum() <= 0.0:
        raise ValueError("No contact on this coupon")
    return w / w.sum()


def depth_of(z, profile):
    """Interpolate the deepest crossing in log-dose, including buried hot spots."""
    a = np.flatnonzero(profile >= 1.0)
    if not a.size:
        return 0.0
    i = a[-1]
    if i + 1 == len(z):
        raise ValueError("Response extends beyond the computational domain")
    values = np.log(np.maximum(1e-300, profile[i : i + 2][::-1]))
    return float(np.interp(0.0, values, z[i : i + 2][::-1]))


def pulse(
    duration_s,
    nominal_w=20.0,
    *,
    n=3,
    h=500.0,
    covered=True,
    tip=Electrode(),
    bath_c=25.0,
    step_s=0.002,
    tail_s=20.0,
    relax_s=0.01,
    half_width_mm=6.0,
    thickness_mm=7.0,
    device="cpu",
):
    """Hold the assumed disk for one pulse, uncover and follow residual heat."""
    t0 = perf_counter()
    count = _steps(duration_s, step_s)
    watts, saline = tip.split(nominal_w)
    i = round(n * half_width_mm)
    x = np.arange(-i, i + 1) / n
    layers = round(thickness_mm * n)
    dx = 1 / n
    z = (np.arange(layers) + 0.5) * dx
    f = Field(np.full((len(x), len(x), layers), MATERIAL), dx, device=device)
    f.source(irradiance(x, x, layers, dx, tip))
    sink = np.zeros(f.shape)
    g = surface_conductance(PROPERTIES[MATERIAL].conductivity, dx, h)
    sink[:, :, 0] = g * (1.0 - disk(x, x, dx, tip.radius_mm) if covered else 1.0)
    f.boundary(sink)
    t = np.full(3, 37.0)
    omega = np.zeros_like(t)
    times = [None] * 3
    peak = 37.0
    for k in range(count):
        f.advance(step_s, watts, bath_c=bath_c)
        line = f.temperature.numpy()[i, i]
        peak = max(peak, float(line.max()))
        u = np.interp(DEPTH_MM, z, line)
        if watts:
            increment = kinetic(0.5 * (t + u)) * step_s
            for j in np.flatnonzero((omega < 1) & (omega + increment >= 1)):
                times[j] = float(step_s * (k + (1.0 - omega[j]) / increment[j]))
            omega += increment
        t = u
    # Continue on the fine clock during rapid early cooling.
    sink[:, :, 0] = g
    f.boundary(sink)
    early = min(0.20, tail_s)
    for dt, total in [(step_s, early), (relax_s, tail_s - early)]:
        for _ in range(_steps(total, dt)):
            f.advance(dt, 0.0, bath_c=bath_c)
    b = f.balance()
    if b.relative > 1.0e-6:
        raise RuntimeError("Heat balance failed")
    return dict(
        nominal_w=nominal_w,
        share=tip.share,
        radius_mm=tip.radius_mm,
        penetration_mm=tip.penetration_mm,
        nominal_j=nominal_w * duration_s,
        saline_excluded_j=saline * duration_s,
        duration_s=duration_s,
        pitch_mm=dx,
        step_s=step_s,
        tail_s=tail_s,
        relax_s=relax_s,
        h_w_m2_k=h,
        covered=covered,
        bath_c=bath_c,
        shape=list(f.shape),
        peak_c=peak,
        omega_mm=depth_of(z, f.omega.numpy()[i, i]),
        dose_mm=depth_of(z, f.dose.numpy()[i, i]),
        crossing_s=times,
        **asdict(b),
        relative=b.relative,
        wall_s=perf_counter() - t0,
    )


def comparison(record):
    p = record["nominal_w"] * record["share"]
    out = {}
    ok = True
    if p == 7.0:
        ref = REFERENCE_DEPTHS[record["duration_s"]]
        for k, target in zip(("omega_mm", "dose_mm"), ref, strict=True):
            d = record[k] - target
            ok = ok and abs(d) <= 1 / 3.0
            out[k + "_error"] = d
    if record["duration_s"] >= max(REFERENCE_TIMES.get(p, [math.inf])):
        values = []
        for t, target in zip(record["crossing_s"], REFERENCE_TIMES[p], strict=True):
            diff = t / target - 1.0 if t is not None else None
            ok = ok and diff is not None and abs(diff) <= 0.2
            values.append(diff)
        out["time_relative"] = values
    if not out:
        raise ValueError("No comparable reference condition")
    return dict(out, within=ok)
