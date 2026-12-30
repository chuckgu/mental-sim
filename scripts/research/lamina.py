"""Compare layered runs, motor budgets and non-clinical alert assumptions."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math

from drillbench.studio.lamina import Experiment, Lamina, normal_sweep, alarm_and_limit
from drillbench.studio.milling import Mill
from drillbench.studio.fluted import EDGES, RATIOS
from drillbench.studio.contact_law import ball_contact, reaction
from drillbench.studio.sweep import simulate


def jobs():
    return {
        "nominal": {},
        "fraction_low": {"fraction": 0.13},
        "fraction_high": {"fraction": 0.35},
        "pitch_half": {"h": 1 / 6},
        "interval_half": {"dt": 0.001},
        "both_half": {"h": 1 / 6, "dt": 0.001},
        "normal_half": {"feed": 2.0, "increment": 0.5, "rpm": 60000.0},
        "normal_deep": {"feed": 3.0, "increment": 1.0, "rpm": 60000.0},
        "power_low": {"power": 60.0},
        "power_high": {"power": 120.0},
        "forced": {"feed": 7.0, "rpm": 20000.0, "increment": 1.0, "power": 60.0},
        "locked": {"feed": 7.0, "rpm": 0.0, "increment": 1.0},
        "narrow": {"width": 0.0},
    }


def one(key):
    options = jobs()[key]
    h = options.pop("h", 1 / 3)
    dt = options.pop("dt", 0.002)
    t = Lamina(fraction=options.pop("fraction", 0.24))
    case = Experiment(lamina=t, **options)
    try:
        r = simulate(case, h=h, dt=dt, capture=False)
        s = r.summary
        return key, {
            attr: val
            for attr, val in s.items()
            if attr
            not in (
                "through",
                "wall_s",
                "wall_per_sim_s",
                "extrapolations",
                "specimen",
                "tool",
                "engine",
                "task",
                "emissions",
                "model",
            )
        }
    except (ValueError, RuntimeError, ArithmeticError) as e:
        return key, dict(failed=str(e))


def band(data):
    return [float(min(data)), float(max(data))]


def references():
    sweeps = {}
    axial = {}
    for layer in (0.3, 0.5, 0.75, 1.0):
        sweeps[str(layer)] = {}
        for tilt in (20.0, 90.0):
            for repeat in (False, True):
                result = []
                for z in EDGES:
                    for k in RATIOS:
                        m = replace(
                            Mill.for_stage("bulk"), rpm=60000.0, edges=z, normal_ratio=k
                        )
                        result.append(
                            normal_sweep(
                                m,
                                layer,
                                2.0 if layer == 0.5 else 3.0,
                                tilt=tilt,
                                previous=repeat,
                            )
                        )
                sweeps[str(layer)][f"{int(tilt)}_{'later' if repeat else 'first'}"] = (
                    dict(
                        force_n=band([math.hypot(*x.force_n) for x in result]),
                        torque_nmm=band([x.torque_nm * 1000.0 for x in result]),
                        power_w=band([x.drive_w for x in result]),
                    )
                )
        alarm, limit = alarm_and_limit(layer)
        sweeps[str(layer)].update(alarm_n=alarm, hold_n=limit)
    for v in (1.0, 2.0, 3.0, 4.0):
        loads = []
        for z in EDGES:
            for k in RATIOS:
                for rpm in (60000.0, 80000.0):
                    m = replace(Mill.for_stage("bulk"), edges=z, normal_ratio=k)
                    patch = ball_contact(
                        m.radius, m.radius, v, rpm, z, plunge=True, order=96
                    )
                    loads.append(float(reaction(patch, m.coefficients).force_n[2]))
        axial[str(v)] = band(loads)
    return dict(sweeps=sweeps, hemisphere_axial_n=axial)


def report():
    with ProcessPoolExecutor(max_workers=8) as pool:
        data = dict(pool.map(one, jobs()))
    return dict(changes=jobs(), tests=data, reference=references())


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
