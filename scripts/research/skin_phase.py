"""Reversible latent heat. No measured clinical endpoints enter these runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from drillbench.skin import Laser, Spray
from drillbench.skin.heat import Heat, Mesh, INSULATED, LATENT_J_KG
from drillbench.skin.materials import THERMAL
from .skin_fixture import large, pulse
from .skin_response import Source
from .skin_vessels import BACKGROUND, DELAYS, DIAMETERS, section

POINTS_C = (100.0, 120.0, 140.0)


def plateau(device="cpu", steps=500):
    """Uniform volumetric heating through complete evaporation and beyond."""
    tissue = THERMAL["blood"]
    tb, start, power = 100.0, 33.0, 1.0e11  # °C, °C, W/m³
    mesh = Mesh.uniform(tissue, (2, 2, 2), 0.1)
    heat = Heat(mesh, device=device, initial_c=start, boiling_c=tb)
    begin = (tb - start) * tissue.capacity / power
    duration = LATENT_J_KG * tissue.water_kg_m3 / power
    dt = (begin + 1.1 * duration) / steps
    source = Source(
        np.full(mesh.shape, power * dt * (mesh.pitch_mm * 1e-3) ** 3), device
    )
    temp, stored = [], []
    for _ in range(steps):
        heat.advance(dt, light=source, bath=INSULATED)
        temp.append(heat.temperatures().item(0))
        stored.append(heat.latent_j())
    t = np.arange(1, steps + 1) * dt
    expected = start + (t - np.clip(t - begin, 0, duration)) * power / tissue.capacity
    flat = np.flatnonzero(np.array(temp) == tb)
    return dict(
        steps=steps,
        dt_s=dt,
        start_s=begin,
        duration_s=duration,
        plateau_samples=len(flat),
        measured_duration_s=len(flat) * dt,
        maximum_error_c=float(np.max(abs(expected - temp))),
        capacity_j=LATENT_J_KG
        * tissue.water_kg_m3
        * heat.size
        * (mesh.pitch_mm * 1e-3) ** 3,
        latent_final_j=stored[-1],
        end_c=temp[-1],
        budget=heat.balance(),
    )


def pairs(mesh, energy, blood, initial, device, bracket):
    """Repeat the human delay comparison for the first vapour endpoint.

    The initial diameter and absorption stay fixed. The second field is
    the reflection in y of the first; the longitudinal average is the
    same. No temperature superposition, even with overlapping pulses.
    """
    heat = Heat(mesh, initial_c=initial, device=device, boiling_c=100)
    single = (bracket["none_j_cm2"] + bracket["first_j_cm2"]) / 2
    pump = 0.8 * single
    answers = []
    for delay in DELAYS:
        # Integer multiples of 0.1 ms between the onsets. Each pulse
        # lasts three ticks. On [1, 3) for delay=0.1 both powers apply.
        lag = round(delay * 10)
        edges = sorted({0, 3, lag, lag + 3})
        errors = []

        def reached(probe):
            heat.reset()
            for a, b in zip(edges, edges[1:]):
                dose = (pump if a < 3 else 0.0) + (probe if a >= lag else 0.0)
                light = (
                    Source(energy * (dose * (b - a) / 3.0), device) if dose else None
                )
                heat.advance(
                    (b - a) * 1e-4,
                    light=light,
                    bath=INSULATED,
                    parts=6 * (b - a) if dose else 1,
                )
            heat.advance(0.0003, bath=INSULATED)
            errors.append(heat.balance()["relative"])
            return bool((heat.phase.vapor.numpy()[blood, 1] > 0.0).any())

        lo, hi = 0.0, single * 1.1
        if reached(lo) or not reached(hi):
            raise ArithmeticError("Paired-pulse vapour transition not bracketed")
        while hi - lo > 0.01:
            mid = (lo + hi) * 0.5
            if reached(mid):
                hi = mid
            else:
                lo = mid
        answers.append(
            dict(
                delay_ms=delay,
                first_pulse_j_cm2=pump,
                none_total_j_cm2=pump + lo,
                first_total_j_cm2=pump + hi,
                maximum_heat_error=max(errors),
            )
        )
    return answers


def tube(diameter, nm, glass, device, *, seed=585, dermal_blood=0.0131):
    """Bracket first vapour in the lumen, not coagulation or a diagnosis.

    The vessel and glass comparisons share the geometry of skin_vessels.
    Report both the linear prediction and a two-sided check with finite
    water in *all* neighbouring cells. Continue for one pulse length after
    emission to check for delayed maxima.
    """
    mesh, unit, blood, _, details = section(
        diameter,
        nm,
        device,
        glass=glass,
        skin=not glass,
        dermal_blood=dermal_blood,
        rays=(4 if glass else 12) << 20,
        seed=seed,
    )
    initial, duration = (22.0, 0.0015) if glass else (33.0, 0.00030)
    control = Heat(mesh, device=device, initial_c=initial)
    control.advance(duration, bath=INSULATED, light=unit, parts=16)
    control.advance(duration, bath=INSULATED)
    slope = float(control.history.numpy()[blood, 0].max())
    energy = unit.quanta.numpy().reshape(mesh.shape) * unit.quantum_j
    thresholds = []
    for point in POINTS_C:
        linear = (point - initial) / slope
        heat = Heat(mesh, device=device, initial_c=initial, boiling_c=point)
        residuals = []

        def boiling(f):
            heat.reset()
            heat.advance(
                duration, bath=INSULATED, light=Source(energy * f, device), parts=16
            )
            heat.advance(duration, bath=INSULATED)
            residuals.append(heat.balance()["relative"])
            return float((heat.phase.vapor.numpy()[blood, 1] > 0).mean())

        low, high = linear - 0.005, linear + 0.005
        while boiling(low) > 0:
            low *= 0.9
        while boiling(high) == 0:
            high *= 1.1
        while high - low > 0.01001:
            mid = (low + high) * 0.5
            if boiling(mid):
                high = mid
            else:
                low = mid
        thresholds.append(
            dict(
                boiling_c=point,
                linear_j_cm2=linear,
                none_j_cm2=low,
                first_j_cm2=high,
                fraction_at_first=boiling(high),
                maximum_heat_error=max(residuals),
            )
        )
    return {
        **details,
        "seed": seed,
        "initial_c": initial,
        "pulse_ms": duration * 1e3,
        "thresholds": thresholds,
        "pairs": []
        if glass
        else pairs(mesh, energy, blood, initial, device, thresholds[0]),
    }


def snapshot(run):
    d = run.damage()
    blood, wall = d["blood"], d["wall"]

    def mean(r, value):
        return float(np.average(value, weights=r.volume_mm3))

    latent = sum(float(a.vapor_mg.sum()) for a in d.values()) * 1e-6 * LATENT_J_KG
    fractions = wall.samples.by_direction
    return dict(
        at_s=run.time_s,
        budget=run.balance(),
        latent_from_regions_j=latent,
        peak_c=float(np.max(blood.peak_c)),
        blood_vapor_mg=float(blood.vapor_mg.sum()),
        cell_peak_sum_mg=float(blood.cell_peak_sum_mg.sum()),
        fraction_reached=mean(blood, blood.fraction_at_boiling),
        fraction_dried=mean(blood, blood.fraction_dried),
        wall_peak_c=float(np.max(wall.peak_c)),
        wall_damage_fraction=mean(wall, wall.fraction_over_one),
        wall_all_directions_sampled=int(np.sum(np.isfinite(fractions).all(axis=1))),
        wall_all_sectors_covered=int(np.sum((fractions == 1).all(axis=1))),
        wall_any_covered=int(np.sum((fractions > 0).any(axis=1))),
        by_segment=dict(
            volume_mm3=blood.volume_mm3.tolist(),
            fraction_reached=blood.fraction_at_boiling.tolist(),
            vapor_mg=blood.vapor_mg.tolist(),
            cell_peak_sum_mg=blood.cell_peak_sum_mg.tolist(),
        ),
    )


def network(device):
    patch = large()
    trials = []
    for point in (None, *POINTS_C):
        run = Laser(patch, device=device, boiling_c=point)
        shot = run.fire(pulse(), 6, Spray(), seed=96000)
        data = [snapshot(run)]
        for t in (0.1, 1.05):
            run.wait(t - run.time_s)
            data.append(snapshot(run))
        trials.append(dict(boiling_c=point, light=shot.light.fractions(), samples=data))
        del run, shot
    return dict(
        seed=96000,
        diameter_mm=pulse().diameter_mm,
        fluence_j_cm2=pulse().fluence_j_cm2,
        duration_ms=6,
        trials=trials,
    )


def run(device):
    return dict(
        latent_j_kg=LATENT_J_KG,
        water_kg_m3={k: v.water_kg_m3 for k, v in THERMAL.items()},
        uniform=[plateau(device, steps) for steps in (125, 500, 2000)],
        network=network(device),
        dierickx=[tube(d, 585, False, device) for d in DIAMETERS],
        backgrounds=[
            tube(d, 585, False, device, dermal_blood=b)
            for b in BACKGROUND
            for d in DIAMETERS
        ],
        kimel=[
            tube(d, nm, True, device) for nm in (585, 595, 600) for d in (100, 200, 337)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.output.write_text(
        json.dumps(run(args.device), indent=2, allow_nan=False) + "\n"
    )
