"""Held-out 532 nm comparisons. Measured responses never set model parameters.

Vargas: 3-D transport in a window illuminated on the subdermal side.
Use the central transverse section of an axially uniform blood vessel.
Pfefer: the probe sees the centre of a broad beam over a cuvette. The OCT
and radiometry acquisitions have different optics and thermal boundaries.
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import json
import sys
import numpy as np

from drillbench.skin.heat import Heat, Mesh, INSULATED
from drillbench.skin.materials import Kinetics, Thermal, THERMAL, WALL, properties
from drillbench.skin.patch import Layer, Patch, Vessel
from drillbench.skin.photons import Beam, Transport
from drillbench.skin.wall import DIRECTIONS, Wall
from scripts.research.skin_response import Source
from scripts.research.skin_vessels import CLEAR, GLASS

# Vargas et al., Fig. 12. Uncooled probit lines, exposure at the window surface.
BINS = {
    "venule": ((50, 80, 7.4), (80, 110, 8.4), (110, 140, 9.6)),
    "arteriole": ((20, 50, 9.5), (50, 80, 10.4), (80, 110, 11.9)),
}
# Independent finite-difference estimates for the uniform-property control.
# The panel uses the photon field as computed, without a fluence multiplier.
OTHER_SOLVER = {
    "venule": ((9.28, 10.36, 11.20), (3.81, 4.08, 4.99)),
    "arteriole": ((11.06, 10.19, 12.00), (5.83, 4.09, 4.45)),
}

# Pfefer et al., Fig. 5. One set of spot sizes, not a fixed-diameter sweep.
OCT_UM = {4.4: 57, 5: 88, 6: 100, 7: 112, 8: 145, 9: 172, 10: 175}
HEMOGLOBIN = Kinetics(7.6e66, 455000.0)  # Lepock, as reported in Table 1
PULSE_S = 0.01
COOL_S = 0.02
PHASES = (("boiling", 100.0), ("linear", None))


@dataclass
class Slice:
    patch: Patch
    joules: np.ndarray
    light: dict
    initial_c: float
    device: str
    uniform: Thermal | None = None

    def solver(self, boiling_c):
        p = self.patch
        mesh = (
            Mesh.uniform(self.uniform, p.labels.shape, p.xy, p.dz)
            if self.uniform
            else Mesh.from_patch(p, 1, [1] * len(p.z))
        )
        heat = Heat(
            mesh, device=self.device, initial_c=self.initial_c, boiling_c=boiling_c
        )
        if self.patch.vessels:
            heat.wall = Wall(_RingGrid(self.patch, heat))
        return heat


@dataclass
class _RingGrid:
    """One heat grid, no nested refinement or coarse handoff."""

    patch: Patch
    heat: Heat
    nest = None
    _coarse = None

    @property
    def device(self):
        return self.heat.device


def window_patch(kind, diameter_um, *, pitch=0.0025, clear=False, deep_mm=0.09):
    """Make the transect *before* averaging light along the vessel.

    The glass is not a heat source. The uncooled comparison has no
    epidermis above the illuminated vessel. Telenkov 2002 gives depths
    on both sides of a similar preparation, not a per-vessel measurement.
    """
    so2 = {"venule": 0.47, "arteriole": 0.85}[kind]
    wall = 0.005 if clear else 0.010
    radius = diameter_um / 2000
    if deep_mm < radius + wall:
        raise ValueError("The vessel must be inside the window")
    if clear:
        # The previous suspended vessel control, including its 5 µm wall.
        layers = (Layer("dermis", 0.64, CLEAR),)
        depth = 0.30
    else:
        layers = (
            Layer("fat", 0.18),
            Layer("dermis", 0.29),
            Layer(
                "back", 0.07, properties("epidermis", 532, 0.04), THERMAL["epidermis"]
            ),
        )
        depth = deep_mm
    v = Vessel(((0, -pitch / 2, depth), (0, pitch / 2, depth)), 2 * radius, wall)
    return Patch(
        (0.64, pitch),
        layers,
        [v],
        pitch_mm=pitch,
        vessel_so2=so2,
        optical_depth_mm=None,
        index=1.0 if clear else 1.37,
        wall=CLEAR if clear else None,
    )


def window(kind, diameter_um, device, *, rays=1 << 24, seed=532, **options):
    p = window_patch(kind, diameter_um, **options)
    # Cross-section at cell pitch, long uniform tube in y. Average over
    # the central 1 mm of the diameter-3 mm beam, not over the penumbra.
    nx = round(4 / p.xy)
    pad = (nx - len(p.x)) // 2
    labels = np.pad(p.labels, ((0, 0), (0, 0), (pad, pad)), mode="edge")
    dy = 0.25
    grid = Transport(
        np.broadcast_to(labels, (len(p.z), 16, nx)),
        (p.xy, dy, p.dz),
        [t.at(532) for t in p.tags],
        index=p.index,
        bottom=1.0,  # distal epidermis faces air
        device=device,
    )
    beam = grid.shoot(Beam(3, 1), rays=rays, seed=seed)
    voxels = beam.quanta.numpy().reshape(beam.shape)[:, 6:10, pad : pad + len(p.x)]
    joules = voxels.mean(axis=1, keepdims=True) * (beam.quantum_j * p.xy / dy)
    tube = p.vessels[0]
    mask = labels_for(p, "blood")
    # At the top of the lumen, dose per volume divided by mu_a
    # estimates local fluence. The incident reference is 1 J/cm².
    top = np.flatnonzero(mask.any(axis=(1, 2)))[0]
    inside = mask[top, 0] & (np.abs(p.x) < 0.010)
    absorption_m = 100 * properties("blood", 532, saturation=p.vessel_so2).absorption_cm
    density = joules / (p.xy**2 * p.dz * 1e-9)
    opt = dict(
        rays=rays,
        seed=seed,
        pitch_um=p.xy * 1e3,
        ledger=beam.fractions(),
        so2=p.vessel_so2,
        wall_um=tube.wall_mm * 1e3,
        depth_um=tube.points_mm[0][-1] * 1e3,
        spot_mm=3,
        layer_um=[t.thickness_mm * 1000 for t in p.layers],
        layer_names=[t.name for t in p.layers],
        incident_index=p.index,
        superficial_gain=float(density[top, 0, inside].mean() / (1e4 * absorption_m)),
        lumen_j_per_mm=float(joules[mask].sum() / p.xy),
        front_to_back=float(
            joules[mask & (p.z[:, None, None] < tube.points_mm[0][2])].sum()
            / joules[mask & (p.z[:, None, None] >= tube.points_mm[0][2])].sum()
        ),
        relative_area=float(
            mask.sum() * p.xy * p.dz / (np.pi * (tube.diameter_mm / 2) ** 2)
        ),
    )
    return Slice(p, joules, opt, 37.0 if options.get("clear") else 33.0, device)


def labels_for(patch, name):
    return np.isin(
        patch.labels, [i for i, t in enumerate(patch.tags) if t.name == name]
    )


def dry_fraction(heat, mask):
    """Warn when a peak temperature goes beyond the water model."""
    if heat.boiling_c is None:
        return None
    vapor = heat.phase.vapor.numpy()[mask.ravel(), 1]
    capacity = heat.phase.available.numpy()[mask.ravel()]
    return float((vapor >= capacity).mean())


def wall_trial(section, heat, fluence, *, cool_s=COOL_S):
    heat.reset()
    heat.wall.reset()
    source = Source(section.joules * fluence, section.device)
    heat.advance(PULSE_S, light=source, bath=INSULATED)
    heat.advance(cool_s, bath=INSULATED)
    w = heat.wall.read()
    blood = labels_for(section.patch, "blood")
    peak = section.initial_c + float(np.max(heat.state()[..., 0][blood]))
    omega = w.omega[0]
    if omega.size != DIRECTIONS or not np.isfinite(omega).all():
        raise ArithmeticError("Incomplete wall")
    return dict(
        fluence=fluence,
        directions=int((omega >= 1).sum()),
        omega=omega.tolist(),
        wall_peak_c=w.peak_c[0].tolist(),
        blood_peak_c=peak,
        blood_dried=dry_fraction(heat, blood),
        heat_error=heat.balance()["relative"],
    )


def bracket(trial, tolerance=0.01):
    """Bound the first simultaneous hit, independently of the measured dose."""
    lo, hi = trial(1.0), trial(16.0)
    while hi["directions"] < DIRECTIONS and hi["fluence"] < 128:
        lo, hi = hi, trial(hi["fluence"] * 2)
    if lo["directions"] == DIRECTIONS or hi["directions"] < DIRECTIONS:
        raise ArithmeticError("No all-around wall transition in the test interval")
    while hi["fluence"] - lo["fluence"] > tolerance:
        mid = trial((lo["fluence"] + hi["fluence"]) * 0.5)
        if mid["directions"] == DIRECTIONS:
            hi = mid
        else:
            lo = mid
    return lo, hi


def vessel_trial(section, observed, *, cool_s=COOL_S):
    results = {
        "source": section.light,
        "initial_c": section.initial_c,
        "cool_s": cool_s,
    }
    for label, point in PHASES:
        heat = section.solver(point)

        def trial(dose):
            return wall_trial(section, heat, dose, cool_s=cool_s)

        lo, hi = bracket(trial)
        results[label] = dict(
            bracket=[lo["fluence"], hi["fluence"]],
            threshold=(hi["fluence"] + lo["fluence"]) * 0.5,
            below=lo["directions"],
            above=hi["directions"],
            at_ed50=trial(observed),
            at_threshold=hi,
        )
    return results


def cuvette(beam_mm, device, *, open_top=False, pitch=0.0025, rays=1 << 24, seed=532):
    """3-D light, 1-D heat under the central square millimetre.

    The article gives 4.3% loss at the two interfaces for the sealed
    sample. Enter the optically matched liquid with that energy removed,
    rather than taking a second Fresnel loss at the same boundary.
    """
    so2 = 0.47
    layers = []
    transmittance, angle, index = (1.0, 22.0, 1.33) if open_top else (0.957, 0.0, 1.0)
    if not open_top:
        layers.append(Layer("glass", 0.50, CLEAR, GLASS))
    optical = properties("blood", 532, saturation=so2)
    layers.append(Layer("blood", 2.0, optical))
    p = Patch((pitch, pitch), layers, pitch_mm=pitch, optical_depth_mm=None)
    # 64 by 64 cells of pitch 0.1 mm, central 10 by 10 cells.
    nz = round(2.0 / pitch)
    grid = Transport(
        np.zeros((nz, 64, 64), np.uint16),
        (0.1, 0.1, pitch),
        [optical],
        index=index,
        device=device,
    )
    beam = grid.shoot(
        Beam(beam_mm, transmittance, tilt_deg=angle), rays=rays, seed=seed
    )
    z = (
        beam.quanta.numpy()
        .reshape(beam.shape)[:, 27:37, 27:37]
        .sum(axis=(1, 2), dtype=np.float64)
    )
    joules = np.zeros(p.labels.shape)
    # Column area (pitch² mm²) divided by the 1 mm² sampling area.
    joules[-nz:, 0, 0] = z * beam.quantum_j * pitch**2
    ledger = beam.fractions()
    meta = dict(
        spot_mm=beam_mm,
        rays=rays,
        seed=seed,
        open=open_top,
        angle_deg=angle,
        fraction_entered=transmittance * (1 - ledger["specular"]),
        so2=so2,
        pitch_um=pitch * 1e3,
        ledger=ledger,
    )
    return Slice(p, joules, meta, 22.0, device)


def gel(omega, dz_um):
    indices = np.flatnonzero(omega >= 1.0)
    return dict(
        thickness_um=float(len(indices) * dz_um),
        onset_um=float(indices[0] * dz_um) if len(indices) else None,
        bottom_um=float((indices[-1] + 1) * dz_um) if len(indices) else None,
        intervals=int(np.sum(np.diff(indices) > 1) + bool(len(indices))),
    )


def cell_trial(column, dose, *, cool_s=COOL_S):
    p = column.patch
    mesh = Mesh.from_patch(p, 1, [1] * len(p.z))
    blood = labels_for(p, "blood")
    source = Source(column.joules * dose, column.device)
    results = dict(fluence=dose, initial_c=column.initial_c, cool_s=cool_s)
    for label, point in PHASES:
        h = Heat(
            mesh,
            device=column.device,
            initial_c=column.initial_c,
            boiling_c=point,
            laws=(HEMOGLOBIN, WALL),
        )
        h.advance(PULSE_S, light=source, bath=INSULATED)
        t = h.temperatures()[blood]
        h.advance(cool_s, bath=INSULATED)
        states = h.state()[blood]
        results[label] = dict(
            peak_c=column.initial_c + float(states[:, 0].max()),
            blood_dried=dry_fraction(h, blood),
            face_peak_c=column.initial_c + float(states[0, 0]),
            face_at_end_c=float(t[0]),
            heat_error=h.balance()["relative"],
            engine=gel(states[:, 3], p.dz * 1000),
            hemoglobin=gel(states[:, 2], p.dz * 1000),
        )
    return results


def oct_spot(dose):
    if 2.5 <= dose <= 6:
        return 5
    if 6.5 <= dose <= 7.5:
        return 4
    if 8 <= dose <= 13:
        return 3
    raise ValueError("No spot size reported at this exposure")


def oct_series(device, **options):
    series = []
    for spot in (5, 4, 3):
        c = cuvette(spot, device, **options)
        rows = []
        for dose, measured in OCT_UM.items():
            if oct_spot(dose) == spot:
                rows.append(dict(measured_um=measured, **cell_trial(c, dose)))
        series.append(dict(source=c.light, rows=rows))
    thermal = cuvette(3, device, open_top=True, **options)
    camera = dict(source=thermal.light, **cell_trial(thermal, 12))
    return dict(oct=series, camera=camera)


def surroundings(case):
    """Primary case: wet connective tissue over the exposed vessel.

    Use dermal thermal properties, retaining the exact optical source,
    wall and lumen of the paired adipose sensitivity case.
    """
    p = case.patch
    outer, *inner = p.layers
    layers = [replace(outer, thermal=THERMAL["dermis"]), *inner]
    q = Patch(
        (len(p.x) * p.xy, p.xy),
        layers,
        p.vessels,
        pitch_mm=p.xy,
        vessel_so2=p.vessel_so2,
        index=p.index,
        optical_depth_mm=None,
    )
    if not np.array_equal(q.labels, p.labels):
        raise ArithmeticError("Thermal control moved the vessel")
    return replace(case, patch=q)


def uniform_control(kind, diameter_um, device):
    """Repeat the independent solver's simplified window with the engine.

    One set of thermal properties throughout, 30 µm nominal cover,
    reflecting sides. Report the local fluence gain without applying
    it to the absorbed energy a second time.
    """
    h = 0.005
    wall, so2 = {"venule": (0.005, 0.65), "arteriole": (0.010, 0.95)}[kind]
    diameter = diameter_um * 0.001
    z0 = round((0.030 + wall + diameter / 2) / h) * h

    def patch(width):
        line = ((0, -width / 2, z0), (0, width / 2, z0))
        return Patch(
            (1.2, width),
            [Layer("dermis", 0.5)],
            [Vessel(line, diameter, wall)],
            pitch_mm=h,
            vessel_so2=so2,
            dermal_blood=0.005,
        )

    photons = patch(0.4)
    seed, rays = 96, 12 << 20
    light = photons.medium(532, device=device).shoot(
        Beam(3, 1), rays=rays, seed=seed, sides="mirror"
    )
    joules = np.asarray(light.dose_j, float).mean(axis=1, keepdims=True)
    p = patch(h)
    top = (
        labels_for(p, "blood")
        & (np.abs(p.x) < h)
        & (p.z[:, None, None] < z0 - diameter / 2 + 1.5 * h)
    )
    mu_m = 100 * properties("blood", 532, saturation=so2).absorption_cm
    gain = joules[top].mean() / ((h * 0.001) ** 3 * mu_m * 1e4)
    meta = dict(
        rays=rays,
        seed=seed,
        pitch_um=h * 1000,
        depth_um=z0 * 1000,
        wall_um=wall * 1000,
        so2=so2,
        ledger=light.fractions(),
        superficial_gain=float(gain),
    )
    return Slice(p, joules, meta, 30.0, device, THERMAL["blood"])


def insulated_column(c):
    """Remove just the thermal contact with glass, not its optical loss."""
    p = c.patch
    blood = labels_for(p, "blood")
    if np.any(c.joules[~blood]):
        raise ArithmeticError("Expected a nonabsorbing cover")
    q = Patch((p.xy, p.xy), [p.layers[-1]], pitch_mm=p.xy, optical_depth_mm=None)
    return replace(c, patch=q, joules=c.joules[blood].reshape(q.labels.shape))


def window_series(device, *, seed=532, rays=1 << 24):
    out = []
    for family, ranges in BINS.items():
        for i, (low, high, published) in enumerate(ranges):
            diameter = (low + high) // 2
            print(f"Window {family} {diameter} µm", file=sys.stderr, flush=True)
            assumptions = dict(
                kind=family, lumen_um=diameter, bin_um=[low, high], observed=published
            )
            case = window(family, diameter, device, seed=seed, rays=rays)
            assumptions["dermal_heat"] = vessel_trial(surroundings(case), published)
            assumptions["fat_heat"] = vessel_trial(case, published)
            clear = window(family, diameter, device, seed=seed, rays=rays, clear=True)
            assumptions["suspended"] = vessel_trial(clear, published)
            assumptions["uniform"] = vessel_trial(
                uniform_control(family, diameter, device), published, cool_s=0.035
            )
            assumptions["independent_solver"] = dict(
                boiling=OTHER_SOLVER[family][0][i], linear=OTHER_SOLVER[family][1][i]
            )
            out.append(assumptions)
    return out


def sensitivity(device):
    # One fixed diameter to test the sensitivity to sampling,
    # transverse cell size, and post-irradiation integration interval.
    family = "venule"
    diameter = 95
    observed = 8.4

    def make(**options):
        return surroundings(window(family, diameter, device, **options))

    base = make()
    away = {s: insulated_column(cuvette(s, device)) for s in (3, 4, 5)}
    return dict(
        family=family,
        lumen_um=diameter,
        measured=observed,
        initial_29c=vessel_trial(replace(base, initial_c=29.0), observed),
        at_switch_off=vessel_trial(base, observed, cool_s=0.0),
        at_45ms=vessel_trial(base, observed, cool_s=0.035),
        more_time=vessel_trial(base, observed, cool_s=0.08),
        other_seed=vessel_trial(make(seed=533), observed),
        coarser=vessel_trial(make(pitch=0.005), observed),
        finer=vessel_trial(make(pitch=0.00125), observed),
        cell_coarser=oct_series(device, pitch=0.005),
        cell_more_time=cell_trial(cuvette(3, device), 10, cool_s=0.08),
        cell_other_seed=cell_trial(cuvette(3, device, seed=533), 10),
        cell_insulated=[cell_trial(away[oct_spot(f)], f) for f in OCT_UM],
    )


def compare(device):
    data = dict(
        wavelength_nm=532,
        pulse_ms=1000 * PULSE_S,
        post_pulse_ms=1000 * COOL_S,
        primary="dermal_heat",
        hamster=window_series(device),
        blood=oct_series(device),
        controls=sensitivity(device),
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    encoded = json.dumps(compare(args.device), allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")
