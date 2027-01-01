"""Independent vessel experiments. Predictions use no reported endpoint as input.

Reduce the central, axially uniform section of a tube to x,z for diffusion.
Light still propagates and scatters in 3D. The scored central band is far
from the end of the illuminated cylinder on the diffusion length scale.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from drillbench.skin import Beam, Patch, Optical, Thermal
from drillbench.skin.heat import Heat, Mesh, INSULATED
from drillbench.skin.materials import properties, THERMAL, WALL
from drillbench.skin.photons import Transport
from .skin_response import Source, record, Response

CLEAR = Optical(0, 0, 0)
GLASS = Thermal(1.2, 1.85e6)  # approximate borosilicate for all tubes
DELAYS = (0.1, 1.0, 3.0, 10.0)
DIAMETERS = (24, 29, 39, 58)
BACKGROUND = (0.01, 0.02, 0.05, 0.10)


def section(
    diameter_um,
    nm,
    device,
    *,
    skin=False,
    dermal_blood=0.0131,
    glass=False,
    dz=0.0025,
    rays=4 << 20,
    seed=585,
):
    # The clear experiments have no scatterers outside the lumen, so
    # it suffices to illuminate the middle 0.5 mm of a long tube.
    radius = diameter_um / 2000.0
    depth = 0.30
    if skin:
        # A tangentially tilted uniform beam through a full skin stack.
        # Average along 1.6 mm of the tube. Tilting in the opposite
        # direction is equivalent by y reflection. Use skin-plane fluence.
        w = round(6.4 / dz)
        dy, ny = 0.20, 32
        line = Patch((dz, dz), pitch_mm=dz, dermal_blood=dermal_blood)
        xz = np.broadcast_to(line.labels[:, 0], (len(line.z), w)).copy()
        optical = [t.at(nm) for t in line.tags]
        media = [t.thermal for t in line.tags]
        beam = Beam(
            5.0, 1.0 / math.cos(math.radians(15.0)), tilt_deg=15.0, azimuth_deg=90.0
        )
        subset = slice(12, 20)
        index = line.index
    else:
        w = round(0.64 / dz)
        dy, ny = 0.025, 24
        xz = np.zeros((w, w), np.uint16)
        optical = [CLEAR]
        media = [GLASS if glass else THERMAL["dermis"]]
        beam = Beam(0.5, 1.0)
        subset = slice(10, 14)
        index = 1.0
    blood = len(optical)
    optical.extend(
        (
            properties("blood", nm, saturation=0.85),
            properties("wall", nm, dermal_blood=dermal_blood, saturation=0.47)
            if skin
            else CLEAR,
        )
    )
    media.extend((THERMAL["blood"], GLASS if glass else THERMAL["wall"]))
    x = (np.arange(w) + 0.5 - 0.5 * w) * dz
    z = (np.arange(len(xz)) + 0.5) * dz
    r = np.hypot(z[:, None] - depth, x[None, :])
    xz[r <= radius + 0.005] = blood + 1
    xz[r <= radius] = blood
    grid = Transport(
        np.broadcast_to(xz[:, None, :], (len(xz), ny, w)),
        (dz, dy, dz),
        optical,
        index=index,
        extension=line.extension if skin else None,
        device=device,
    )
    light = grid.shoot(beam, rays=rays, seed=seed)
    ledger = light.fractions()
    # Average along y, rescale the sampled slice to the heat-mesh pitch.
    crop = round(0.32 / dz)
    columns = slice(w // 2 - crop, w // 2 + crop)
    part = np.s_[: 2 * crop, :, columns]
    score = light.quanta.numpy().reshape(light.shape)[part][:, subset, :]
    energy = score.mean(axis=1, keepdims=True) * (light.quantum_j * dz / dy)
    labels = xz[:, None, :][part]
    lumen = labels == blood
    wall = labels == blood + 1

    def field(name):
        return np.array([getattr(q, name) for q in media], np.float32)[labels]

    mesh = Mesh(
        field("k"),
        field("capacity"),
        dz,
        np.full(len(labels), dz),
        field("water_kg_m3"),
    )
    source = Source(energy, device)
    longitudinal = z[: len(labels), None, None] < depth
    front = energy[lumen & longitudinal].sum()
    back = energy[lumen & ~longitudinal].sum()
    details = dict(
        lumen_um=diameter_um,
        dermal_blood=dermal_blood if skin else None,
        lumen_so2=0.85,
        step_um=dz * 1e3,
        wavelength_nm=nm,
        rays=rays,
        resolved_area_mm2=float(lumen.sum() * dz * dz),
        expected_area_mm2=math.pi * radius**2,
        front_to_back=float(front / back),
        photon_error=ledger["error"],
    )
    return mesh, source, np.flatnonzero(lumen), np.flatnonzero(wall), details


def suspended(diameter, device):
    mesh, source, blood, wall, meta = section(diameter, 585, device)
    trials = []
    initial = 37.0
    for ms, exposures in ((0.45, (3.0, 4.0, 5.0, 6.0)), (10.0, (7.0,))):
        # Fixed spectra, no blood flow. Report one pulse and three
        # identical exposures returning to the initial temperature.
        for f in exposures:
            heat = Heat(mesh, initial_c=initial, device=device, boiling_c=100.0)
            scaled = Source(
                source.quanta.numpy().reshape(mesh.shape) * source.quantum_j * f, device
            )
            heat.advance(ms * 0.001, bath=INSULATED, light=scaled, parts=16)
            heat.advance(0.02, bath=INSULATED)
            history = heat.history.numpy()
            omega = history[wall, 3]
            trials.append(
                dict(
                    ms=ms,
                    fluence=f,
                    peak_blood_c=initial + float(history[blood, 0].max()),
                    boiled_fraction=float(
                        (heat.phase.vapor.numpy()[blood, 1] > 0).mean()
                    ),
                    peak_wall_c=initial + float(history[wall, 0].max()),
                    max_wall_omega=float(omega.max()),
                    wall_over_one=float((omega >= 1.0).mean()),
                    three_over_one=float((3 * omega >= 1.0).mean()),
                    heat_error=heat.balance()["relative"],
                )
            )
    return {**meta, "initial_c": initial, "trials": trials}


def glass_tube(diameter, nm, device):
    mesh, source, blood, _, meta = section(diameter, nm, device, glass=True)
    initial = 22.0
    heat = Heat(mesh, device=device, initial_c=initial)
    heat.advance(0.0015, bath=INSULATED, light=source, parts=16)
    rise = float(heat.history.numpy()[blood, 0].max())
    return {
        **meta,
        "initial_c": initial,
        "rise_per_unit": rise,
        "heat_error": heat.balance()["relative"],
        "threshold_j_cm2": (100.0 - initial) / rise,
    }


def double(diameter, device, *, dermal_blood=0.0131):
    mesh, source, _, wall, meta = section(
        diameter, 585, device, skin=True, dermal_blood=dermal_blood, rays=12 << 20
    )
    initial = 33.0
    heat = Heat(mesh, initial_c=initial, device=device)
    # Exact common time grid, including the overlapping first pair.
    per_tick = math.ceil(1.0e-4 / heat.dt)
    a, dta = record(heat, 0.00030, INSULATED, wall, source, steps=3 * per_tick)
    b, dtb = record(heat, 0.040, INSULATED, wall, steps=400 * per_tick)
    slope = np.concatenate((a, b)).astype(float) - initial
    dt = np.r_[dta, dtb]
    unit = Response(initial, slope, dt, WALL)
    single = unit.threshold()
    first = 0.8 * single
    total = []
    for delay in DELAYS:
        i = round(delay * 10) * per_tick
        following = Response(
            initial + slope * first, np.pad(slope[:-i], ((i, 0), (0, 0))), dt, WALL
        )
        total.append(first + following.threshold())
    return {
        **meta,
        "single_j_cm2": single,
        "energy_error": heat.balance()["relative"],
        "combined_j_cm2": total,
        "relative": (np.array(total) / single).tolist(),
        "wall_peak_c": unit.maximum(single),
    }


def audit(device):
    # A central, normal ray through the lumen has Beer optical depth
    # mu_a*diameter if scattering is suppressed. Score front, back and exit.
    out = []
    for pitch in (0.010, 0.005, 0.0025):
        for diameter in (50, 100):
            grid = Transport(
                np.zeros((round(diameter * 0.001 / pitch), 1, 1), np.uint16),
                pitch,
                [Optical(191, 0, 0.0)],
                index=1.0,
                plane=True,
                device=device,
            )
            q = grid.shoot(Beam(0.5, 1.0), 1 << 20, seed=96)
            front, back = (
                (q.dose_j / q.incident_j).reshape(2, -1).sum(axis=1)
                if grid.shape[0] % 2 == 0
                else (None, None)
            )
            trans = math.exp(-191.0 * diameter / 1e4)
            estimate = q.fractions()["transmitted"]
            out.append(
                dict(
                    diameter_um=diameter,
                    pitch_um=pitch * 1e3,
                    exact=trans,
                    transmission=estimate,
                    front_back_exact=1.0 / math.sqrt(trans),
                    front_back=float(front / back) if front is not None else None,
                )
            )
    for diameter in (50, 100):
        for pitch in (0.01, 0.005, 0.0025):
            *_, meta = section(diameter, 585, device, dz=pitch)
            out.append(meta)
    return out


def run(device):
    return dict(
        shadow=audit(device),
        nelson=[suspended(d, device) for d in (50, 90, 130)],
        kimel=[
            glass_tube(d, nm, device) for nm in (585, 595, 600) for d in (100, 200, 337)
        ],
        dierickx=dict(
            delays_ms=DELAYS,
            by_diameter=[double(d, device) for d in DIAMETERS],
            backgrounds=[
                double(d, device, dermal_blood=b) for b in BACKGROUND for d in DIAMETERS
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = json.dumps(run(a.device), indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(result + "\n")
    else:
        print(result)
