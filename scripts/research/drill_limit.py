"""No-cut Gaussian and steadily receding flat-front limits of the drill solver."""

from argparse import ArgumentParser
from pathlib import Path
import json
import math
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

from drillbench.studio.drill_heat import Bath, Domain, Spec
from drillbench.studio.drill_source import Tape
from drillbench.studio import thermal
from drillbench.studio.thermometry import PROPERTIES, Tissue


def isolated(initial):
    return Spec(
        bone=1.0,
        other_to_water=0.0,
        free_water=0.0,
        initial_c=initial,
        bath=Bath(0.0, 0.0, 0.0),
    )


def report(d):
    q = d.ledger()
    return dict(
        chips_j=q["chips_j"],
        input_j=q["input_j"],
        stored_j=q["stored_j"],
        energy_relative=abs(q["error_j"]) / q["input_j"],
    )


def average(src, start, now, z, width=1 / 3):
    """Integrate the image-source Green function over a physical sensor cube."""

    def mass(distance, spread):
        return ndtr((distance + width / 2) / spread) - ndtr(
            (distance - width / 2) / spread
        )

    def response(tau):
        var = 2 * thermal.DIFFUSIVITY * tau
        return (
            mass(0.0, math.sqrt(src.sigma_x**2 + var))
            * mass(src.feed * (now - tau), math.sqrt(src.sigma_y**2 + var))
            * mass(z, math.sqrt(var))
        )

    area = quad(response, 0.0, now - start, epsabs=1.0e-19, epsrel=1.0e-9)[0]
    return 2 * src.watts / (thermal.HEAT_CAPACITY * width**3) * area


def _overlap(edge, x, width):
    q = np.clip((edge - x) / width + 0.5, 0.0, 1.0)
    return np.diff(q)


def gaussian(n, dt):
    """Compare at the centers of the first three cells under a translating beam."""
    src = thermal.HeatSource(0.070, 0.68, 0.89, 2.0)
    h = 1 / n
    shape = (8 * n + 1, 10 * n + 1, 4 * n)
    d = Domain.uniform(
        shape,
        h,
        capacity=thermal.HEAT_CAPACITY,
        conductivity=thermal.CONDUCTIVITY,
        spec=isolated(thermal.AMBIENT),
    )

    # Integrate the surface footprint over each pixel, without rescaling the tails.
    def edges(m):
        return h * (np.arange(m + 1) - m / 2)

    dx = np.diff(ndtr(edges(shape[0]) / src.sigma_x))
    edge_y = edges(shape[1])
    top = np.arange(shape[2] - 1, math.prod(shape), shape[2], dtype=np.int32)
    start, stop = -0.5, 0.5
    times = [-0.1, 0.2, stop]
    step = 0
    reads, boxes = [], []
    wx, wy = [_overlap(edges(m), 0.0, 1 / 3) for m in shape[:2]]
    # Bound the temporary Gaussian stream size even for the fine reference.
    for end in times:
        final = round((end - start) / dt)
        while step < final:
            count = min(final - step, 100)
            t = (step + np.arange(count) + 0.5) * dt + start
            dy = np.diff(
                ndtr((edge_y[None, :] - src.feed * t[:, None]) / src.sigma_y), axis=1
            )
            heat = dt * src.watts * dx[None, :, None] * dy[:, None, :]
            record = Tape(
                {},
                (),
                np.zeros(shape, np.uint8),
                np.full(count, dt),
                np.arange(count + 1, dtype=np.int64) * len(top),
                np.tile(top, count),
                np.ones(heat.size),
                heat.ravel(),
            )
            d.advance(record, 0, count)
            step += count
        profile = np.einsum("i,j,ijk->k", wx, wy, d.t)[::-1] - thermal.AMBIENT
        for i in range(3):
            sensor_z = (i + 0.5) / 3
            wz = _overlap(h * np.arange(shape[2] + 1), sensor_z, 1 / 3)
            exact = average(src, start, end, sensor_z)
            approx = float(wz @ profile)
            boxes.append(
                dict(t_s=end, z_mm=sensor_z, exact_k=exact, simulated_k=approx)
            )
            z = (i + 0.5) * h
            expected = float(src.rise([end], z, start=start, stop=stop)[0])
            got = float(d.t[shape[0] // 2, shape[1] // 2, -i - 1] - thermal.AMBIENT)
            reads.append(
                dict(
                    t_s=end,
                    z_mm=z,
                    exact_k=expected,
                    simulated_k=got,
                    relative=abs(got - expected) / expected,
                )
            )
    return dict(
        n=n,
        dt_s=dt,
        reads=reads,
        boxes=boxes,
        max_box_error_k=max(abs(x["simulated_k"] - x["exact_k"]) for x in boxes),
        max_relative=max(x["relative"] for x in reads),
        **report(d),
    )


def plane(n, dt):
    """Zero initial excess temperature. Use the last of 8 mm of continuous cuts."""
    p = PROPERTIES[Tissue.CORTICAL]
    c = p.capacity_j_mm3_k
    h = 1 / n
    v = 1 / 6
    q = 0.01
    time = 48.0
    delta = q / (c * v)
    length = p.diffusivity_mm2_s / v
    # The face meets a grid plane at the end of each completed layer.
    per = round(h / (v * dt))
    if not math.isclose(per * v * dt, h):
        raise ValueError("Use an integer number of steps per cell")
    count = 8 * n * per
    shape = (1, 1, 14 * n)
    d = Domain.uniform(
        shape, h, capacity=c, conductivity=p.conductivity * 0.001, spec=isolated(37.0)
    )
    # One new surface source per interval. Its dissipated work per unit area
    # stays fixed as the hot outer layer is carried out.
    layer = np.arange(count, dtype=np.int32) // per
    left = 1 - (np.arange(count) % per + 1) / per
    tape = Tape(
        {},
        (),
        np.zeros(shape, np.uint8),
        np.full(count, dt),
        np.arange(count + 1, dtype=np.int64),
        (shape[2] - 1 - layer).astype(np.int32),
        left,
        np.full(count, q * dt * h * h),
    )
    d.advance(tape, 0, count - per)
    before = d.ledger()["chips_j"]
    d.advance(tape, count - per, count)
    rate = (d.ledger()["chips_j"] - before) / (per * dt * h * h)
    x = h * (np.arange(6 * n) + 0.5)
    approx = d.t.ravel()[: 6 * n][::-1] - 37.0
    exact = delta * np.exp(-x / length)
    error = float(np.abs(approx - exact).max() / delta)
    return dict(
        n=n,
        dt_s=dt,
        time_s=time,
        speed_mm_s=v,
        flux_w_mm2=q,
        thermal_length_mm=length,
        amplitude_k=delta,
        profile_error=error,
        last_layer_w_mm2=rate,
        **report(d),
        profile=[
            dict(
                x_mm=float(x[i]), exact_k=float(exact[i]), simulated_k=float(approx[i])
            )
            for i in sorted({0, 1, 2, n, 2 * n})
        ],
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = {}
    for name, fn, grids in [
        ("plane", plane, (3, 6, 12, 24)),
        ("gaussian", gaussian, (3, 6)),
    ]:
        rows = []
        for n in grids:
            for dt in (0.002, 0.001):
                r = fn(n, dt)
                print(
                    name,
                    n,
                    dt,
                    r.get("profile_error", r.get("max_relative")),
                    r["energy_relative"],
                    flush=True,
                )
                rows.append(r)
        result[name] = rows
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
