"""Analytic controls for the L4 engine. These are numerical tests, not patient data."""

from __future__ import annotations

from math import pi
from types import SimpleNamespace

import numpy as np

from ..spine.anatomy import LO, HI, STEP, SHAPE, VOL
from ..spine.arm import DT
from .rig import CutterStock, Rig, collision_kernel

CENTER = np.array([-9.0, -4.0, 28.0])
AXES = tuple(np.linspace(low, high, n) for low, high, n in zip(LO, HI, SHAPE))
SPECIMENS = (
    Rig(diameter=2.2),
    Rig(diameter=3.3),
    Rig(diameter=4.2),
    Rig(diameter=2.2, shape="oval", tilt_x=-4, tilt_y=7),
    Rig(diameter=3.3, shape="oval", tilt_x=8, tilt_y=-8),
    Rig(diameter=4.2, shape="oval", tilt_x=5, tilt_y=4),
)


def collisions(count=2048, *, seed=702):
    """Compare slice-pruned C++ with an exhaustive distance test on occupied centres.

    Alternate dense clouds, empty space, and near-boundary single point cases.
    Construct a target randomly just inside or outside a radius. The reference
    converts all occupied points to the tool frame using a rotation matrix.
    """
    rng = np.random.default_rng(seed)
    hits = fp = fn = 0
    kernel = collision_kernel()
    for index in range(count):
        voxel = (STEP, 1.0)[index % 2]
        grid = np.zeros((29, 31, 79), dtype="f")
        origin = -np.array(grid.shape) * voxel * 0.5
        rig = Rig(
            tilt_x=rng.uniform(-8, 8),
            tilt_y=rng.uniform(-8, 8),
            tcp=rng.uniform(200, 255),
            shape=("oval" if index % 3 else "ball"),
            diameter=rng.uniform(2.2, 4.2),
        )
        frame = rig.frame(23.0)[1]
        axis = frame[:, 2].copy()
        rotating = bool(index % 4 == 2)
        margin = rng.choice([0.0, 0.12]) + (0 if voxel == STEP else 0.5)
        r = rig.diameter * 0.5 + margin
        height = rig.diameter * 0.5 * rig.aspect("drill") + margin
        shaft = min(rig.diameter * 0.375, 1.08) + margin
        if index % 5 < 3:
            ids = rng.integers(0, grid.shape, size=(int(rng.integers(1, 300)), 3))
            tip = origin + rng.uniform(-4, np.array(grid.shape) + 4) * voxel
        else:
            ids = rng.integers(0, grid.shape, size=(1, 3))
            angle = rng.uniform(-pi, pi)
            direction = np.array([np.cos(angle), np.sin(angle)])
            scale = rng.choice([0.999999, 1.000001])
            if rotating or rng.random() < 0.5:
                offset = np.r_[
                    direction * shaft * scale, rng.uniform(height, rig.reach)
                ]
            else:
                z = rng.uniform(-1, 1)
                offset = np.r_[direction * r * np.sqrt(1 - z * z), z * height] * scale
            tip = origin + ids[0] * voxel - frame @ offset
        grid[tuple(ids.T)] = 1
        tx, ty, tz = ((origin + ids * voxel - tip) @ frame).T
        radial2 = tx**2 + ty**2
        blocked = (
            (tz > (height if rotating else 0))
            & (tz <= rig.reach)
            & (radial2 < shaft**2)
        )
        if not rotating:
            blocked |= (radial2 / r**2 + (tz / height) ** 2) < 1
        expected = bool(np.any(blocked))
        actual = bool(
            kernel(
                grid.ctypes.data,
                *grid.shape,
                origin.ctypes.data,
                voxel,
                tip.ctypes.data,
                axis.ctypes.data,
                r,
                height,
                shaft,
                rig.reach,
                int(rotating),
            )
        )
        hits += int(expected)
        fp += int(actual and not expected)
        fn += int(expected and not actual)
    return dict(
        samples=count,
        seed=seed,
        hits=hits,
        misses=count - hits,
        false_positive=fp,
        false_negative=fn,
    )


def phantom(rig):
    b = SimpleNamespace(
        initial=np.ones(tuple(SHAPE), dtype="f"),
        axes=AXES,
        goal=np.ones(tuple(SHAPE), dtype=bool),
        allowed=np.ones(tuple(SHAPE), dtype=bool),
    )
    arm = SimpleNamespace(
        tool=0, data=SimpleNamespace(xmat=rig.frame(23.0)[1].reshape(1, 9))
    )
    return CutterStock(b, rig, arm)


def reset(stock):
    stock.field.fill(1)
    stock.wear.fill(0)
    stock.removed.clear()
    stock.hit = stock.spill = 0


def _count(rig, tip, step):
    # Independent ellipsoid quadratic form on a finer virtual lattice.
    frame = rig.frame(23.0)[1]
    r = rig.diameter / 2
    radii = np.array([r, r, r * rig.aspect("drill")])
    q = frame @ np.diag(radii**-2) @ frame.T
    extent = radii.max() + step
    ranges = []
    for i in range(3):
        offset = tip[i] - LO[i]
        ranges.append(
            np.arange(
                np.floor((offset - extent) / step),
                np.ceil((offset + extent) / step) + 1,
            )
            * step
            - offset
        )
    x, y, z = np.ix_(*ranges)
    quad = (
        q[0, 0] * x * x
        + q[1, 1] * y * y
        + q[2, 2] * z * z
        + 2 * (q[0, 1] * x * y + q[1, 2] * y * z + q[0, 2] * x * z)
    )
    return int(np.count_nonzero(quad < 1))


def _error(exact, estimates):
    error = (np.array(estimates) / exact - 1) * 100.0
    return dict(
        mean_abs_pct=float(np.abs(error).mean()),
        max_abs_pct=float(np.abs(error).max()),
        bias_pct=float(error.mean()),
    )


def volume_series(count=24, *, seed=710):
    """A stationary fully engulfed bit at unit spin reaches complete wear by 0.5 s."""
    rng = np.random.default_rng(seed)
    result = []
    for rig in SPECIMENS:
        stock = phantom(rig)
        exact = 4 * pi * (0.5 * rig.diameter) ** 3 * rig.aspect("drill") / 3
        volumes = [[], [], []]
        mismatch = 0
        for case in range(count):
            reset(stock)
            tip = CENTER + rng.uniform(-0.5, 0.5, 3) * STEP
            # Static geometry permits grouping the linear wear increments.
            # The first trial exercises every 2 ms increment to check that premise.
            steps = round(0.5 / DT) if case == 0 else 1
            for _ in range(steps):
                stock.contact(tip, 1.0, 1.0, 0.5 / steps)
            mismatch += abs(len(stock.removed) - _count(rig, tip, STEP))
            volumes[0].append(len(stock.removed) * VOL)
            for n, div in enumerate((2, 4), 1):
                ds = STEP / div
                volumes[n].append(_count(rig, tip, ds) * ds**3)
        result.append(
            dict(
                shape=rig.shape,
                diameter_mm=rig.diameter,
                tilt_deg=[rig.tilt_x, rig.tilt_y],
                samples=count,
                seed=seed,
                analytic_mm3=exact,
                voxel_mismatch=mismatch,
                base=_error(exact, volumes[0]),
                half=_error(exact, volumes[1]),
                quarter=_error(exact, volumes[2]),
            )
        )
    return result


def force_series(count=128, *, seed=718):
    """Integrate the radial penalty over the lower hemisphere of a uniform solid."""
    rng = np.random.default_rng(seed)
    rows = []
    for rig in SPECIMENS[:3]:
        radius = rig.diameter * 0.5
        exact = np.array([0.0, 0.0, 2.6 * pi * radius**3 / 12])
        stock = phantom(rig)
        forces = []
        for _ in range(count):
            tip = CENTER + rng.uniform(-0.5, 0.5, 3) * STEP
            stock.field[:] = AXES[2] <= tip[2]
            forces.append(stock.contact(tip, 0.0, 1.0, DT))
        measured = np.array(forces)
        norm = np.linalg.norm(exact)
        rows.append(
            dict(
                diameter_mm=rig.diameter,
                samples=count,
                seed=seed,
                expected_z_n=float(norm),
                mean_xyz_n=measured.mean(0).tolist(),
                relative_vector_error_pct=float(
                    100 * np.linalg.norm(measured.mean(0) - exact) / norm
                ),
                p95_single_error_pct=float(
                    100
                    * np.percentile(np.linalg.norm(measured - exact, axis=1), 95)
                    / norm
                ),
            )
        )
    return rows


def _plunge(rig, speed, dt):
    stock = phantom(rig)
    stock.field[:] = AXES[2] <= CENTER[2] + 0.12
    duration = 2.0
    tip = CENTER + np.array([0.025, 0.091, 2.5])
    force = []
    for n in range(1, round(duration / dt) + 1):
        # End after exactly 8 mm for fast trials. No phantom boundary contact.
        target = tip - [0, 0, min(n * dt * speed, 8.0)]
        normal = stock.contact(target, 1.0, 1.0, dt)
        force.append(float(np.linalg.norm(normal)))
    return dict(
        step_ms=1000 * dt,
        cut_mm3=len(stock.removed) * VOL,
        impulse_ns=sum(force) * dt,
        peak_n=max(force),
    )


def time_series():
    """Prescribed motion isolates wear and reaction from the arm and the tissue solver."""
    result = []
    for rig in (SPECIMENS[1], SPECIMENS[4]):
        for speed in (2, 4, 7):
            trials = [_plunge(rig, speed, dt) for dt in (DT, DT / 2, DT / 4)]

            def delta(k):
                return abs(trials[0][k] / trials[-1][k] - 1) * 100

            result.append(
                dict(
                    shape=rig.shape,
                    feed_mm_s=speed,
                    volume_delta_pct=delta("cut_mm3"),
                    impulse_delta_pct=delta("impulse_ns"),
                    peak_delta_pct=delta("peak_n"),
                    samples=trials,
                )
            )
    return result


def replay_control(code):
    from .core import Runtime
    from .instrument import sample_project

    e = Runtime()
    trials = []
    for policy in ("rig_goal", "rig_access", "rig_intact"):
        for lag in (0, 1):
            p = e.open(code, policy, lag)
            sample = sample_project(e, dict(project=p, index=0, tick=105, compare=0))
            summary = sample["summary"]
            m = sample["score"]
            trials.append(
                dict(
                    case=code,
                    policy=policy,
                    lag_ms=lag * 100,
                    digest=p["paths"][0]["digest"],
                    **summary,
                    cut_mm3=m["cut"],
                    overrun_mm3=m["spill"],
                    peak_drill_n=m["peak_drill_load"],
                    peak_probe_n=m["peak_probe_load"],
                    mass_balance=m["max_balance"],
                )
            )
    return trials


def validation(workers=4, controls=False):
    from concurrent.futures import ProcessPoolExecutor
    from ..navigation import CASES
    from .rig import ENGINE

    d = dict(
        format="drillbench.numerics/1",
        engine=ENGINE,
        resolution_mm=STEP,
        step_s=DT,
        collision=collisions(),
        volumes=volume_series(),
        force=force_series(),
        refinement=time_series(),
    )
    if controls:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = sum(pool.map(replay_control, CASES), [])

        def group(records):
            return dict(
                trials=len(records),
                contacts=sum(r["guard_overlap_samples"] > 0 for r in records),
                max_overlap_samples=max(r["guard_overlap_samples"] for r in records),
                peak_missed_n=max(r["peak_missed_n"] for r in records),
                mean_missed_n=float(np.mean([r["peak_missed_n"] for r in records])),
                max_tracking_mm=max(r["max_tracking_mm"] for r in records),
                max_balance_error=max(r["mass_balance"] for r in records),
                cuts=sum(r["cut_mm3"] > 0 for r in records),
                overruns=sum(r["overrun_mm3"] > 0 for r in records),
                probe_touches=sum(r["peak_probe_n"] > 1e-6 for r in records),
            )

        d.update(
            aggregates={
                policy: group([r for r in rows if r["policy"] == policy])
                for policy in ("rig_goal", "rig_access", "rig_intact")
            },
            trials=rows,
        )
    return d
