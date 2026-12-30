"""Contact, support, breakthrough and independent occupied-voxel checks."""

from dataclasses import asdict
import itertools
import json
import math
import numpy as np

from drillbench.studio.cut import ENGINE, Layer
from drillbench.studio.milling import CuttingGrid, Mill
from drillbench.studio.servo import Drive, Support


def coupon(h, mill, thickness=2.0, material=Layer.CORTEX, *, edge_x=False):
    n = math.ceil(4.0 / h)
    x = np.arange(-n, n + 1) * h
    z = x + h * 0.5
    # A 4 mm blocked axial command can move the tip laterally by >4 mm.
    # Leave a full burr of material beyond that expected displacement.
    ny = math.ceil(7.0 / h)
    y = np.arange(-ny, ny + 1) * h
    mask = np.broadcast_to(
        (z < 0.0) & (z >= -thickness), (len(x), len(y), len(z))
    ).copy()
    if edge_x:
        mask[x < 0] = False
    return CuttingGrid((x, y, z), mask.astype("f"), np.full(mask.shape, material), mill)


def check_overlap(g, tip):
    """All surviving voxels, no broad phase, independent of contact class."""
    active = g.solid & (g.wear < 1.0)
    if not active.any():
        return 0.0
    distance = np.linalg.norm(g.xyz[active] - tip, axis=-1)
    return max(
        0.0, float(np.max(g.mill.radius - distance + g.h * (0.5 - g.wear[active])))
    )


def run(grid, start, direction, feed, distance, dt, support, *, audit=False):
    arm = Drive(grid, start, support=support)
    alarm = gap = delta = peak = balance = depth = limited = stalled = 0.0
    pore = 0.0
    steady = []
    low = grid.mill.rpm
    active = 0
    for tick in range(1, math.ceil(distance / (feed * dt)) + 1):
        command = start + direction * min(distance, feed * (tick * dt))
        s = arm.step(command, dt)
        low = min(low, s.next_rpm)
        depth = max(depth, float((s.tip_mm - start) @ direction))
        limited += dt * (s.utilization > 1.0)
        stalled += dt * s.stalled
        alarm += dt * s.alarm
        peak = max(peak, s.load_n)
        balance = max(balance, s.balance_n)
        pore += float(s.pore_release["volume_mm3"].sum())
        gap = max(gap, s.overlap_mm)
        if audit:
            independently = check_overlap(grid, s.tip_mm)
            if independently > s.overlap_mm + 1e-10:
                raise ArithmeticError("Unreported penetration")
            gap = max(gap, independently)
        if direction[0] == 1 and tick * dt > distance / feed - 0.4:
            steady.append(
                (s.load_n, s.tip_mm[2], s.cut.velocity_mm_s[0], s.cut.rate_mm3_s)
            )
        if s.cut.removed_mm3 > 0 and s.utilization <= 1.0:
            active += 1
            law = math.hypot(*s.cut.force_n)
            delta = max(delta, abs(s.load_n - law) / max(law, 1.0e-12))
    extra = {}
    if steady:
        from drillbench.studio.contact_law import ball_contact, reaction

        avg, z, f, rate = np.mean(steady, axis=0)
        m = grid.mill
        cap = ball_contact(
            m.radius, float(m.radius - z), float(f), m.rpm, m.edges, tilt_deg=90.0
        )
        reference = reaction(cap, grid.law)
        nominal = math.hypot(*reference.force_n)
        extra.update(
            steady_n=float(avg),
            analytic_n=nominal,
            constant_cap_difference=abs(float(avg) / nominal - 1),
            constant_cap_rate_difference=abs(float(rate) / reference.rate_mm3_s - 1),
        )
    extra.update(
        tip_at_command_mm=s.tip_mm.tolist(),
        reaction_at_command_n=s.force_n.tolist(),
        spring_at_command_n=s.spring_n.tolist(),
    )
    if grid.mill.rpm == 0 and (grid.layers == Layer.CORTEX).all():
        # During motion lateral drift adds damping and inertia. Report the
        # original loading interval separately from a 200 ms settling hold.
        for _ in range(round(0.2 / dt)):
            s = arm.step(command, dt)
            depth = max(depth, float((s.tip_mm - start) @ direction))
            balance = max(balance, s.balance_n)
            gap = max(gap, s.overlap_mm)
        extra.update(
            hold_s=0.2, held_tip_mm=s.tip_mm.tolist(), held_force_n=s.force_n.tolist()
        )
    return dict(
        engine=ENGINE,
        law=grid.mill.law,
        rpm=grid.mill.rpm,
        watts=grid.mill.max_power_w,
        h_mm=grid.h,
        dt_s=dt,
        feed_mm_s=feed,
        distance_mm=distance,
        peak_force_n=peak,
        alarm_s=alarm,
        lag_mm=float(s.lag_mm @ direction),
        spring_n=float(s.spring_n @ direction),
        final_axial_n=float(-s.force_n @ direction),
        deepest_mm=depth,
        largest_blocked_mm=gap,
        limited_s=limited,
        stalled_s=stalled,
        lowest_rpm=low,
        active_steps=active,
        max_force_difference=delta,
        balance_n=balance,
        volume_mm3=grid.total_mm3,
        mineral_mm3=grid.mineral_mm3,
        compacted_mm3=arm.compacted_mm3,
        pore_release_mm3=pore,
        crush_work_j=arm.crush_j,
        work_j=grid.drive_j,
        work_error_j=abs(grid.residual_j),
        servo_error_j=abs(arm.total_residual_j),
        volume_error_mm3=abs(grid.total_mm3 - grid.mineral_mm3 - grid.marrow_mm3),
        geom_error_mm3=abs(
            float(grid.wear.sum()) * grid.h**3 - grid.total_mm3 - arm.compacted_mm3
        ),
        **extra,
        **(arm.releases[0] if arm.releases else {}),
    )


def press(
    law="size:bite",
    h=1 / 3,
    dt=0.002,
    *,
    rpm=20000,
    feed=7,
    depth=1.6,
    material=Layer.CORTEX,
    support=Support(),
    watts=90.0,
    audit=False,
):
    g = coupon(
        h, Mill(law=law, rpm=rpm, plate=False, max_power_w=watts), material=material
    )
    return run(
        g,
        np.array([0.0, 0.0, g.mill.radius]),
        np.array([0.0, 0.0, -1.0]),
        feed,
        depth,
        dt,
        support,
        audit=audit,
    )


def breakthrough(
    law="size:bite",
    h=1 / 3,
    dt=0.002,
    *,
    rpm=60000.0,
    feed=1.0,
    support=Support(),
    thickness=1.0,
):
    g = coupon(h, Mill(law=law, rpm=rpm), thickness)
    return run(
        g,
        np.array([0.0, 0.0, g.mill.radius]),
        np.array([0.0, 0.0, -1.0]),
        feed,
        thickness + 0.7,
        dt,
        support,
    )


def sweep(
    law="size:bite",
    h=1 / 3,
    dt=0.002,
    *,
    rpm=60000.0,
    feed=2.0,
    depth=0.5,
    support=Support(),
    mill=None,
):
    g = coupon(h, mill or Mill(law=law, rpm=rpm, plate=False), edge_x=True)
    pos = np.array([-g.mill.radius - h / 2, 0.0, g.mill.radius - depth])
    return run(g, pos, np.array([1.0, 0.0, 0.0]), feed, 4.0, dt, support)


def compliance():
    """Replicate the 10 N virtual perturbation on the unmodified UR model."""
    from drillbench.spine.arm import Arm, build_model

    m = build_model()
    target = np.array([-5.0, -8.0, 35.65])
    cols = []
    for e in np.eye(3):
        arm = Arm(m, target)
        for _ in range(150):
            arm.step(target, 10.0 * e)
        cols.append((arm.tip - target) / 10.0)
    c = np.array(cols).T
    return dict(
        position_mm=target.tolist(),
        force_n=10.0,
        samples=150,
        mm_n=c.tolist(),
        projected_n_mm=(1 / c.diagonal()).tolist(),
        magnitude_n_mm=(1 / np.linalg.norm(c, axis=0)).tolist(),
    )


def exercise(job):
    law, h, dt = job
    return dict(
        law=law,
        h_mm=h,
        dt_s=dt,
        stopped=press(law, h, dt, rpm=0.0, feed=4.0, depth=4.0),
        overload=press(law, h, dt, audit=True),
        stall=press(law, h, dt, depth=4.0, audit=True),
        normal=sweep(law, h, dt),
        panel=breakthrough(law, h, dt),
    )


def report():
    from concurrent.futures import ProcessPoolExecutor

    jobs = list(
        itertools.product(
            ("size:bite", "size-slip:speed"), (1 / 3, 1 / 6), (0.002, 0.001)
        )
    )
    with ProcessPoolExecutor(max_workers=8) as pool:
        runs = list(pool.map(exercise, jobs))
    sensitivity = []
    for hard in (1000.0, 3200.0, 4000.0):
        for stress in (0.56, 1.92, 3.71):
            support = Support(hard_n_mm=hard, yield_mpa=stress)
            sensitivity.append(
                dict(
                    k_n_mm=hard,
                    yield_mpa=stress,
                    crush=press(
                        rpm=0.0,
                        feed=4.0,
                        depth=0.45,
                        material=Layer.TRABECULAR,
                        support=support,
                    ),
                    stop=press(rpm=0.0, feed=4.0, depth=4.0, support=support),
                )
            )
    return dict(
        calibration=compliance(),
        assumed=asdict(Support()),
        runs=runs,
        sensitivity=sensitivity,
    )


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
