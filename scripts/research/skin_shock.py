"""A constant-temperature and non-rectangular pulse check with no parameter fit.

Supply the original image extracted from page 3 of Lukač et al. (2019).
Only the integrated results leave the analysis. The measured profile
and the underlying figure are not distributed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from drillbench.skin.materials import SKIN, BULK, HeatShock, Kinetics
from drillbench.studio.thermometry import R_GAS


def isothermal(law, seconds):
    """Temperature for unit damage by scalar bisection."""
    lo, hi = -250.0, 1000.0
    if law.rate(lo) * seconds >= 1 or law.rate(hi) * seconds < 1:
        raise ValueError("Unit damage not bracketed")
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if law.rate(m) * seconds < 1:
            lo = m
        else:
            hi = m
    return float(hi)


def profile(path):
    # Measured black solid trace is above the dashed simulation. Exclude
    # the time guides, arrowheads, peak guide and axes. Use the centre of
    # the upper stroke, interpolating only gaps and the labelled endpoints.
    with Image.open(path) as im:
        if im.size != (988, 724) or im.mode != "L":
            raise ValueError("Expected the original grayscale JPEG of Fig. 2")
        ink = np.asarray(im) < 105
    times = [0.0, 1.0, 8.0]
    heights = [0.0, 1.0, (574.0 - 415.0) / (574.0 - 193.0)]
    for col in range(290, 943):
        if 357 <= col <= 370:
            continue
        y = np.flatnonzero(ink[199:570, col]) + 199
        if not y.size:
            continue
        line = np.split(y, np.flatnonzero(np.diff(y) > 1) + 1)[0]
        times.append((col - 284.0) / 82.5)
        heights.append((574.0 - line.mean()) / (574.0 - 193.0))
    if len(times) < 600:
        raise ValueError("Could not read the solid temperature trace")
    t = (np.arange(8000) + 0.5) * 0.001
    order = np.argsort(times)
    return np.interp(t, np.array(times)[order], np.array(heights)[order])


def stacked(temp, dt, law=SKIN):
    """Separate diagnostic based on eq. 7, not the engine's time integral.

    For each temperature interval approximate the effective Arrhenius
    line by the tangent in 1/T at its constant-exposure critical point.
    Below the asymptotic duration use the infinite-T tangent. The source
    does not specify these numerical choices.
    """
    t = np.sort(temp + 273.15)
    duration = (len(t) - np.arange(len(t))) * dt
    lo = np.zeros_like(t)
    hi = np.ones_like(t) / 200
    (a, b, c, d), p = law.parameters

    def parts(inverse):
        return p * (b * inverse - a), p * (d * inverse - c)

    for _ in range(50):
        m = (lo + hi) * 0.5
        too_long = np.logaddexp(*parts(m)) > p * np.log(duration)
        lo, hi = np.where(too_long, lo, m), np.where(too_long, m, hi)
    x, y = parts(lo)
    w = np.exp(x - np.logaddexp(x, y))
    e = b * w + d * (1 - w)
    log_a = e * lo - np.logaddexp(x, y) / p
    rate = np.exp(log_a - e / t)
    increments = rate.copy()
    increments[1:] -= np.exp(log_a[1:] - e[1:] / t[:-1])
    return float(duration @ increments)


def report(path):
    norm = profile(path)
    printed = HeatShock(Kinetics(SKIN.long.frequency_s, 56700), SKIN.short, SKIN.power)
    cases = []
    for ms in [1.5, 3, 10, 40, 1000]:
        cases.append(
            dict(
                ms=ms,
                **{
                    name: isothermal(law, ms / 1000)
                    for name, law in [
                        ("vhs_c", SKIN),
                        ("bulk_c", BULK),
                        ("printed_c", printed),
                        ("long_process_c", SKIN.long),
                    ]
                },
            )
        )
    rows = []
    for initial in [18.0, 20.0, 25.0, 33.0, 37.0]:
        temp = initial + (121.0 - initial) * norm
        dt = 1.0e-6
        omega = float(SKIN.rate(temp).sum() * dt)
        rows.append(
            dict(
                initial_c=initial,
                omega=omega,
                offset_percent=100 * (omega - 1),
                stacked_estimate=stacked(temp, dt),
                at_laser_stop=float(SKIN.rate(temp[:1000]).sum() * dt),
                at_window_end_c=float(temp[-1]),
                rate_at_end_s=float(SKIN.rate(temp[-1])),
                bulk_omega=float(BULK.rate(temp).sum() * dt),
            )
        )
    return dict(
        isothermal=cases,
        gas_constant=R_GAS,
        peak_c=121.0,
        window_ms=8.0,
        dt_us=1.0,
        shape=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    data = json.dumps(report(a.figure), indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(data + "\n")
    else:
        print(data)
