"""Fractional plate perforation and discretisation study, no clinical data."""

import itertools
import json
import math

import numpy as np

from drillbench.studio.cut import Layer, Mechanism
from drillbench.studio.milling import Mill, CuttingGrid


def coupon(
    law,
    *,
    h=1 / 3,
    dt=0.002,
    feed=1.0,
    rpm=60000.0,
    edge=False,
    fracture=True,
    depth_mm=1.0,
):
    material = Layer.CORTEX
    mill = Mill(law=law, diameter=3.3, rpm=rpm, plate=fracture)
    n = math.ceil(3.0 / h)
    x = np.arange(-n, n + 1) * h
    z = x + h * 0.5
    mask = np.broadcast_to((z < 0.0) & (z >= -depth_mm), (len(x),) * 3).copy()
    if edge:
        mask[x > 0.8] = False
    stock = CuttingGrid(
        (x, x, z), mask.astype("f"), np.full(mask.shape, material), mill
    )
    start = np.array([0.0, 0.0, mill.radius])
    axis = np.array([0.0, 0.0, 1.0])
    p = start.copy()
    geometric = None
    peak = 0.0
    for tick in range(1, round((depth_mm + 0.2) / (feed * dt)) + 1):
        t = tick * dt
        pos = start - axis * (feed * t)
        e = stock.advance(p, pos, axis, rpm, dt)
        peak = max(peak, float(e.force_n[2]))
        p = pos
        if (
            geometric is None
            and (1.0 - stock.wear[n, n, mask[n, n]]).sum() * h < 1.0e-8
        ):
            geometric = t
    return dict(
        law=law,
        spacing_mm=h,
        dt_s=dt,
        feed_mm_s=feed,
        rpm=rpm,
        edge=edge,
        plate_enabled=fracture,
        width_mm=2 * mill.radius,
        first_break=stock.breaks[0] if stock.breaks else None,
        through_s=geometric,
        plate_mineral_mm3=float(stock.mode_mm3[Mechanism.PLATE]),
        peak_axial_n=peak,
        peak_torque_nm=stock.peak_torque_nm,
        peak_power_w=stock.peak_w,
        drive_j=stock.drive_j,
        feed_j=stock.feed_j,
        heat_j=stock.heat_j,
        stored_j=stock.elastic_j,
        fracture_j=stock.fracture_j,
        kinetic_j=stock.kinetic_j,
        volume_mm3=stock.total_mm3,
        mineral_mm3=stock.mineral_mm3,
        marrow_mm3=stock.marrow_mm3,
        mrr_max_mm3_s=stock.peak_rate_mm3_s,
        drive_limited_s=dt * stock.saturated,
        volume_residual_mm3=stock.total_mm3 - stock.mineral_mm3 - stock.marrow_mm3,
        stock_residual_mm3=float(stock.total_mm3 - stock.wear.sum() * h**3),
        work_residual_j=stock.residual_j,
        max_step_work_residual_j=stock.max_residual_j,
    )


def exercise(args):
    law, h, dt, edge, fracture = args
    return coupon(law, h=h, dt=dt, edge=edge, fracture=fracture)


def report():
    from concurrent.futures import ProcessPoolExecutor

    settings = list(
        itertools.product(
            ("size:bite", "size-slip:speed"),
            (1 / 3, 1 / 6),
            (0.002, 0.001),
            (False, True),
            (True, False),
        )
    )
    with ProcessPoolExecutor(max_workers=8) as pool:
        return list(pool.map(exercise, settings))


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
