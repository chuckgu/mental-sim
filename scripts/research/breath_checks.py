"""Is vertebral motion applied once? Reintegrate the six joints in the lab.

This small stopped-burr check uses no tracking or controller policy. It also
reports numerical damping of an exactly solvable support pulse.
"""

import math

import numpy as np
from scipy.optimize import root

from drillbench.studio.actuation import Robot
from drillbench.studio.breath import Breath, Coupled, Support
from drillbench.studio.lamina import TOP, RADIUS
from drillbench.studio.sweep import Sweep, Action


def response(dt):
    s = Support()
    z = s.damping_ratio
    w = math.sqrt(s.k / s.m)
    u = w * math.sqrt(1 - z * z)
    errors = []
    for j in range(round(0.08 / dt)):
        s.accept(s.preview(dt), 1.0)
        t = (j + 1) * dt
        exact = (
            math.exp(-z * w * t) * (math.cos(u * t) + z * w * math.sin(u * t) / u) - 1
        ) / s.k
        errors.append(abs(exact - s.x))
    return max(errors)


def lab(dt):
    """Back the same laboratory goal by the same recorded physical load.

    Solve for displacements from the unshifted robot directly. Neither its
    target nor its force inputs contain a position, velocity or acceleration
    of the support.
    """
    start = TOP + np.array([0.0, 0.0, RADIUS + 0.20])
    plant = Robot(start, location=start)
    world = Sweep(start=start, dt=dt)
    moving = Coupled(world, Breath(1.1, 0.1), Support())
    peak = discrepancy = max_defect = passive = peak_velocity = 0.0
    work = error = split = absolute = 0.0
    min_x = 0.0
    goal = start.copy()
    for i in range(round(0.45 / dt)):
        vz = -1.0 if i < round(0.12 / dt) else (4.0 if i >= round(0.24 / dt) else 0.0)
        for entry in moving.intervals(Action((0.0, 0.0, vz), 0.0)):
            row = entry.tick
            live = row.sample
            h = live.cut.dt_s
            f = live.force_n
            goal[2] += h * row.factor * vz
            v = plant.prepare(goal, h, world.drive.support.response_s)
            solution = root(
                plant.residual,
                v * h,
                args=(f,),
                options={"xtol": 1.0e-10, "eps": 1.0e-19},
            )
            if math.hypot(*solution.fun) > 1.0e-6:
                raise ArithmeticError("Inconsistent reference lab update")
            tip = plant.advance(solution.x, f)
            discrepancy = max(discrepancy, math.dist(entry.lab_tip, tip))
            peak = max(peak, live.load_n)
            peak_velocity = max(peak_velocity, abs(entry.velocity_mm_s))
            min_x = min(min_x, entry.yielded_mm)
            passive = max(passive, abs(entry.spring_residual_nmm))
            max_defect = max(max_defect, abs(entry.work_residual_nmm))
            error += entry.work_residual_nmm
            split += abs(entry.work_residual_nmm)
            work += entry.breath_work_nmm + entry.command_work_nmm
            absolute += abs(entry.breath_work_nmm) + abs(entry.command_work_nmm)
    return dict(
        dt_s=dt,
        lab_error_mm=discrepancy,
        support_max_residual_nmm=passive,
        coupled_max_residual_nmm=max_defect,
        coupled_residual_nmm=error,
        coupled_l1_residual_nmm=split,
        sum_absolute_work_nmm=absolute,
        net_work_nmm=work,
        peak_n=peak,
        min_x_mm=min_x,
        peak_speed_mm_s=peak_velocity,
        largest_step_response_error_mm=response(dt),
        retries=moving.retries,
    )


def checks():
    return [lab(dt) for dt in (0.002, 0.001, 0.0005)]


if __name__ == "__main__":
    import json

    print(json.dumps(checks(), indent=2, allow_nan=False))
