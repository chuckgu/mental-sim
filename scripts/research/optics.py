"""Fixed-width optical controls independent of chamber motion or cutting policy."""

import argparse
import json
from pathlib import Path

import numpy as np

from drillbench.studio.current import Chamber, Fluid, Boundary
from drillbench.studio.cloud import Source, SUSPENDED, DEPOSITED
from drillbench.studio.particles import Particles
from drillbench.studio.visibility import Aperture, SUPPORT_MM
from drillbench.studio.turbidity import (
    Meter,
    SCALE,
    CAM,
    WIDTH,
    K,
    SIZE,
    FOCAL,
    ROI,
    clarity,
)
from drillbench.studio.lamina import TOP


def rays():
    y, x = np.indices(ROI.shape)
    xy = np.stack([x, y], axis=-1) + (1.0 - WIDTH) / 2
    k = 1.0 + 4.0 * K * (xy**2).sum(axis=-1) / WIDTH**2
    v = CAM.axes[2] + (xy @ CAM.axes[:2]) * (k * SIZE / (FOCAL * WIDTH))[..., None]
    return v / np.linalg.norm(v, axis=2)[..., None]


def fixture(box, points, area, state):
    f = Fluid(box)
    wall = np.broadcast_to(box.xyz[2] < -5.0, box.shape) if state == DEPOSITED else None
    f._boundary(wall, Boundary(tip=(0.0, 0.0, 17.0), irrigation=0.0), f.star)
    n = len(points)
    diameter = np.full(n, 0.055)
    sigma = 3.0 if state == SUSPENDED else 1.5
    p = Particles(
        f,
        Source(
            np.zeros(n),
            points,
            np.zeros_like(points),
            diameter,
            np.full(n, 2000.0),
            area * diameter / sigma,
            np.zeros(n, np.int32),
        ),
    )
    p.end = n
    p.status.fill_(state)
    return p


def normal(field, scale, h):
    return float(
        np.exp(-field.numpy()[1:-1, 1:-1, 1:-1].sum(axis=2) / (scale * h**2)).mean()
    )


def uniform(n, count=10000, *, seed=20261230, width=SUPPORT_MM):
    box = Chamber(1 / n)
    points = np.random.default_rng(seed).uniform(box.lower, -box.lower, size=(count, 3))
    total = -np.log(0.273) * np.prod(-2.0 * box.lower[:2])
    p = fixture(box, points, total / count, SUSPENDED)
    ray = rays()
    first = (box.lower - (CAM.origin - TOP)) / ray
    last = (-box.lower - (CAM.origin - TOP)) / ray
    span = np.maximum(np.minimum(first, last).max(axis=2), 0.0)
    length = np.maximum(0.0, np.maximum(first, last).min(axis=2) - span)
    truth = np.exp(-length * total / np.prod(-2.0 * box.lower))
    old = Meter(p)
    original = clarity(old.observe())
    m = Aperture(p, width=width)
    old_half = sampled_meter(p, m)
    original_half = clarity(old_half.observe())
    actual = clarity(m.observe())
    half = clarity(m.half_tau)
    return dict(
        pitch_mm=box.pitch,
        width_mm=width,
        count=count,
        seed=seed,
        half_count=int(m.selected.sum()),
        normal_true=0.273,
        normal_cell=normal(old.bins[0], SCALE, box.pitch),
        normal_cell_half=normal(old_half.bins[0], SCALE, box.pitch),
        normal=normal(m.fields[0], m.scale, box.pitch),
        normal_half=normal(m.half_fields[0], m.scale, box.pitch),
        camera_true=float(truth[ROI].mean()),
        camera_cell=original,
        camera_cell_half=original_half,
        camera=actual,
        camera_half=half,
        area_error=m.area_error(),
        half_area_error=m.area_error(half=True),
    )


def flat(n, amount):
    box = Chamber(1 / n)
    x, y = np.broadcast_arrays(box.xyz[0][1:-1], box.xyz[1][:, 1:-1])
    points = np.column_stack(
        (x.ravel(), y.ravel(), np.full(x.size, -5.0 + box.pitch * 0.01))
    )
    p = fixture(box, points, amount * box.pitch**2, DEPOSITED)
    m = Aperture(p)
    tau = m.observe()
    s = m.floor_detail(tau, 4.78)
    half = m.floor_detail(tau, 4.78, half=True)
    # A ray tilted by gamma traverses a factor 1/|cos(gamma)| more
    # projected cross section than an axial ray in the same uniform layer.
    sample = ROI & (m.reference >= 4.78 - 1.0e-5)
    truth = np.exp(-amount / np.abs(rays()[:, :, 2][sample]))
    return dict(
        pitch_mm=box.pitch,
        area_ratio=amount,
        true=float(np.exp(-amount)),
        visible=normal(m.fields[2], m.scale, box.pitch),
        visible_half=normal(m.half_fields[2], m.scale, box.pitch),
        camera_true=float(truth.mean()),
        camera=s.visible,
        camera_half=half.visible,
        clarity=clarity(tau),
        cover=s.cover,
        area_error=m.area_error(),
        half_area_error=m.area_error(half=True),
    )


def sampled_meter(p, aperture):
    meter = Meter(p)
    meter.area.assign(meter.area.numpy() * 2 * aperture.selected)
    return meter


def moving():
    """Re-measure identical /5 clouds. Neither diagnostic feeds back on motion."""
    from hashlib import sha256
    from drillbench.studio.lavage import policy, Lavage
    from drillbench.studio.wet import record, Experiment, REFLECTED
    from drillbench.studio.bath import Resolution

    for name, choice, width, frames in (
        ("sweep", "none", 3.0, 40),
        ("narrow", "beside", 0.0, 50),
    ):
        tape = record(Experiment(width=width), capture=False)
        for n in (3, 6):
            r = Resolution(pitch=1 / n, reflected=True, hindered_n=4.48, outlet_mm=0.65)
            sim = Lavage(tape, resolution=r)
            p = sim.bath.cloud
            aperture = Aperture(p)
            old_half = sampled_meter(p, aperture)
            rows = []
            err = 0.0
            for step in range(1, frames + 1):
                obs = sim.step(policy(choice, sim.observe()))
                rows.append(
                    [
                        obs.time_s,
                        obs.transmission,
                        clarity(old_half.observe()),
                        clarity(aperture.observe()),
                        clarity(aperture.half_tau),
                    ]
                )
                if step in (frames // 2, frames):
                    err = max(
                        err, aperture.area_error(), aperture.area_error(half=True)
                    )
            if sim.bath.report()["engine"] != REFLECTED or err > 1.0e-6:
                raise RuntimeError("Invalid remeasurement")
            values = np.array(rows)[:, 1:].mean(axis=0)
            yield dict(
                path=name,
                policy=choice,
                engine=REFLECTED,
                pitch_mm=1 / n,
                width_mm=SUPPORT_MM,
                area_error=err,
                count=p.end,
                mask_sha256=sha256(aperture.selected.tobytes()).hexdigest(),
                cell=values[0],
                cell_half=values[1],
                fixed=values[2],
                fixed_half=values[3],
                difference_pp=100.0 * abs(values[2] - values[3]),
                fields=["time_s", "cell", "cell_half", "fixed", "fixed_half"],
                samples=rows,
            )


def report():
    return dict(
        uniform=[uniform(n) for n in (3, 6, 9)],
        flat=[flat(n, a) for n in (3, 6, 9) for a in (0.25, 1.0, 5.0, 7.0)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--with-cuts", action="store_true")
    args = p.parse_args()
    dst = args.out
    if dst.exists():
        p.error("Output already exists")
    results = report()
    if args.with_cuts:
        results["moving"] = []
        for result in moving():
            results["moving"].append(result)
            print({k: v for k, v in result.items() if k != "samples"}, flush=True)
    with dst.open("x") as f:
        json.dump(results, f, allow_nan=False, indent=2)
        f.write("\n")
