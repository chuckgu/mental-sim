"""Prescribed flow over a submerged thermal coupon, separate from the operative task.

Here the through-flow is known and exactly divergence free. This test does
not infer the flow near a real tip or fit device settings to a reported temperature.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import math
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np

from drillbench.studio.current import Boundary, Chamber, FREE, WALL
from drillbench.studio.pressure_flow import PressureFlow
from drillbench.studio.thermometry import Electrode, Tissue, convection
from drillbench.studio.enthalpy import Carrier
from drillbench.studio.heat_transfer import Exchange
from .thermal_coupon import irradiance, depth_of, DEPTH_MM
from drillbench.studio.bioheat import disk
from drillbench.studio.thermometry import kinetic

DISTANCES = np.array([1.0, 5.0, 10.0])
rates = (0.0, 50.0, 100.0, 150.0)


class Channel(Chamber):
    @property
    def shape(self):
        return tuple(2 + round(length / self.pitch) for length in (24.0, 5.0, 2 / 3))


def channel(rate, tip, *, n=3, bath=25.0, dt=0.001):
    if not 0 <= rate <= 150 or n not in (3, 6) or not 0 < dt <= 0.001:
        raise ValueError("Expected one channel geometry and a nonnegative study flow")
    box = Channel(1 / n)
    f = PressureFlow(box, device="cpu")
    f.pose = Boundary((0.0, 0.0, 17.0), irrigation=rate)
    sh = box.shape
    x, y, _ = (v.ravel()[1:-1] for v in box.xyz)
    area = len(y) * (sh[2] - 2) * box.pitch**2
    flags = np.full(sh, WALL, np.int32)
    flags[1:-1, 1:-1, 1:-1] = FREE
    face = np.zeros((*sh, 3), np.float32)
    face[:-1, 1:-1, 1:-1, 0] = rate / (0.06 * area)
    ports = np.zeros_like(face, np.int32)
    ports[0, 1:-1, 1:-1, 0] = -1
    ports[-2, 1:-1, 1:-1, 0] = 2
    f.kind.assign(flags)
    f.face.assign(face)
    f.ports.assign(ports)
    f.last_dt = dt
    f.outward[:2] = [-rate, rate]
    b = Carrier(f)
    b.warm(bath)
    layers = 5 * n
    solid = np.zeros((*sh[:2], sh[2] + layers - 1), np.int32)
    solid[1:-1, 1:-1, :layers] = Tissue.LIGAMENT
    t = Exchange(b, solid, diameter_mm=2 * tip.radius_mm)
    a = np.zeros(solid.shape)
    a[1:-1, 1:-1, :layers] = irradiance(x, y, layers, box.pitch, tip)[:, :, ::-1]
    # Assumed saline bridge over the same disk, uniformly heated across its thickness.
    liquid = np.zeros(sh)
    liquid[1:-1, 1:-1, 1:-1] = a[1:-1, 1:-1, layers - 1, None]
    t.source(a, liquid, tip.share)
    return t, x, y


def probes(temperature, x, radius):
    """Centre height and midplane. Report offsets from both centre and rim."""
    ny = temperature.shape[1]
    nz = temperature.shape[2]
    centre = temperature[
        1:-1, (ny - 1) // 2 : ny // 2 + 1, (nz - 1) // 2 : nz // 2 + 1
    ].mean(axis=(1, 2))
    return np.interp(np.stack((DISTANCES, DISTANCES + radius)), x, centre)


def exposure(
    rate,
    *,
    power=20.0,
    share=0.35,
    depth=0.6,
    n=3,
    bath=25.0,
    duration=1.0,
    dt=0.001,
    covered=False,
    tail=0.0,
):
    start = perf_counter()
    tip = Electrode(share=share, penetration_mm=depth)
    t, x, y = channel(rate, tip, n=n, bath=bath, dt=dt)
    b = t.carrier
    count = round(duration / dt)
    if count < 1 or not math.isclose(count * dt, duration, abs_tol=1e-10):
        raise ValueError("Duration and interval disagree")
    cool = round(tail / dt)
    if cool < 0 or not math.isclose(cool * dt, tail, abs_tol=1.0e-10):
        raise ValueError("Cooling interval and step disagree")
    if covered:
        shield = np.zeros(t.labels.shape)
        shield[1:-1, 1:-1, t.pad] = disk(x, y, 1 / n, tip.radius_mm)
        t.cover(shield)
    z = (np.arange(t.pad + 1) + 0.5) / n
    middle = np.ix_(abs(x) < 0.501 / n, abs(y) < 0.501 / n)

    def line(field):
        d = field.numpy()[1:-1, 1:-1, t.pad :: -1]
        return d[middle].mean(axis=(0, 1))

    def axis(field):
        return depth_of(z, line(field))

    peak = np.zeros((2, 3))
    temperature = np.full((count + 1, len(DEPTH_MM)), 37.0)
    for i in range(count):
        b.advance(dt)
        t.advance(dt, power)
        peak = np.maximum(peak, probes(b.heat.temperature.numpy(), x, tip.radius_mm))
        temperature[i + 1] = np.interp(DEPTH_MM, z, line(t.field.temperature))
    integral = np.cumsum(
        kinetic((temperature[1:] + temperature[:-1]) * 0.5) * dt, axis=0
    )
    times = [
        float(np.interp(1.0, np.r_[0.0, s], np.arange(count + 1) * dt))
        if power and s[-1] >= 1
        else None
        for s in integral.T
    ]
    before = t.report()
    measured = (axis(t.field.omega), axis(t.field.dose))
    t.cover(None)
    for _ in range(cool):
        b.advance(dt)
        t.advance(dt, 0.0)
    report = t.report()
    wet = b.report()

    v = float(b.water.face.numpy()[0, 1, 1, 0])
    return dict(
        covered=covered,
        tail_s=tail,
        crossing_s=times,
        pulse_omega_mm=measured[0],
        pulse_dose_mm=measured[1],
        pulse_solid_vapor_j=before.solid_vapor_j,
        pulse_liquid_vapor_j=before.liquid_vapor_j,
        pulse_error=before.relative,
        flow_ml_min=rate,
        speed_mm_s=v,
        film_w_m2_k=float(convection(v, 1 / n, 2 * tip.radius_mm)),
        width_mm=len(y) / n,
        height_mm=(b.volume.shape[2] - 2) / n,
        power_w=power,
        share=share,
        depth_mm=depth,
        radius_mm=tip.radius_mm,
        pitch_mm=1 / n,
        bath_c=bath,
        duration_s=duration,
        dt_s=dt,
        peak_centre_c=peak[0].tolist(),
        peak_rim_c=peak[1].tolist(),
        omega_mm=axis(t.field.omega),
        dose_mm=axis(t.field.dose),
        energy=asdict(report),
        relative=report.relative,
        water_relative=wet.volume_error,
        substeps_max=b.peak_substeps,
        wall_s=perf_counter() - start,
    )


def scenarios():
    for label, args in (
        ("base", {}),
        ("sham", dict(power=0.0)),
        ("weak", dict(power=10.0)),
        ("strong", dict(power=40.0)),
        ("low-share", dict(share=0.2)),
        ("high-share", dict(share=0.5)),
        ("shallow", dict(depth=0.3)),
        ("deep", dict(depth=1.2)),
        ("cool", dict(bath=20.0)),
        ("warm", dict(bath=32.0)),
        ("half-step", dict(dt=0.0005)),
    ):
        for q in rates:
            yield label, dict(rate=q, **args)


def plan(*, long=False):
    for label, setting in scenarios():
        if long and label != "base":
            continue
        for n in (3, 6):
            for cover in (False, True):
                key = f"{label}-{n}-" + ("covered" if cover else "wet")
                yield key, dict(setting, n=n, covered=cover, tail=20.0 if long else 0.0)


def compute(plan_item):
    k, args = plan_item
    r = exposure(**args)
    print(
        k,
        r["flow_ml_min"],
        *(
            round(x, 4)
            for x in [
                r["peak_centre_c"][0],
                r["peak_rim_c"][0],
                r["omega_mm"],
                r["dose_mm"],
                r["wall_s"],
            ]
        ),
        flush=True,
    )
    return dict(condition=k, **r)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--long",
        action="store_true",
        help="Base pulse followed by 20 s of uncovered cooling",
    )
    args = p.parse_args()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        cases = list(pool.map(compute, plan(long=args.long)))
    with args.out.open("x") as f:
        json.dump(
            dict(
                protocol="submerged-plate/1", offsets_mm=DISTANCES.tolist(), cases=cases
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
