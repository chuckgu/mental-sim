"""Compare six fixed optical/thermal endpoints against vascular experiments.

Optics run in three dimensions. Axially average deposition over the central
millimetre before integrating a transverse slice. No measured dose is passed
to the solver or to its search for a first crossing.
"""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np

from drillbench.skin import Beam, Layer, Patch, Vessel
from drillbench.skin.heat import INSULATED
from drillbench.skin.photons import Transport
from .skin_closure import BINS, Slice, labels_for, surroundings, window
from .skin_response import Source
from .skin_flow_stats import EAR_LIMITS, compare, observations


DIRECTIONS = (1, 8, 12, 16)
ENDPOINTS = ("wall_1", "wall_8", "wall_12", "wall_16", "blood_100", "blood_half")
DELAYS = (20, 90)  # ms from the end of light emission
PULSES = (6, 20, 40)


@dataclass(frozen=True)
class Geometry:
    study: str
    vessel: str
    lumen_um: int
    depth_um: int
    pulses_ms: tuple[float, ...]

    def illuminate(self, device):
        if self.study == "vargas":
            return surroundings(window(self.vessel, self.lumen_um, device))
        if self.study == "li":
            return illuminate(dorsal(self.lumen_um, self.depth_um), 5, 30.0, device)
        if self.study == "aung":
            return illuminate(ear(self.lumen_um, self.depth_um), 7, 30.0, device)
        raise ValueError(self.study)


def geometries():
    for lumen in (60, 90, 120, 160):
        for depth in (90, 150):
            yield Geometry("li", "window", lumen, depth, PULSES)
    for vessel, lumens in (("branch", (90, 105, 120)), ("main", (150, 225, 300))):
        for lumen in lumens:
            for depth in (200, 300, 500):
                yield Geometry("aung", vessel, lumen, depth, (0.45, 1.5))
    for vessel, bins in BINS.items():
        for lo, hi, _ in bins:
            yield Geometry("vargas", vessel, (lo + hi) // 2, 90, (10,))


def ear(lumen_um, depth_um, *, pitch=0.0025):
    """Aung: unpigmented, intact pinna. A 17.5 µm layer spans seven cells.

    The study did not measure the epidermis, axis depths or temperature.
    INHAND reports 16–18 µm for rabbit pinnae. Keep the window's overall
    thickness and starting temperature. Allow room for a 300 µm lumen.
    """
    depth = depth_um * 0.001
    tube = Vessel(((0, -pitch / 2, depth), (0, pitch / 2, depth)), lumen_um * 0.001)
    return Patch(
        (1.28, pitch),
        (Layer("epidermis", 0.0175), Layer("dermis", 0.9825)),
        [tube],
        pitch_mm=pitch,
        melanin=0,
        vessel_so2=0.85,
        optical_depth_mm=None,
    )


def dorsal(lumen_um, depth_um, *, pitch=0.0025):
    """Li, 595 nm. Exposed dermis in a 1 mm window, no overlying glass."""
    if depth_um < lumen_um / 2 + 10:
        raise ValueError("The 10 micrometre wall would protrude through the surface")
    depth = depth_um * 0.001
    tube = Vessel(((0, -pitch / 2, depth), (0, pitch / 2, depth)), lumen_um * 0.001)
    return Patch(
        (0.64, pitch),
        (Layer("dermis", 1.0),),
        [tube],
        pitch_mm=pitch,
        vessel_so2=0.85,
        optical_depth_mm=None,
    )


def illuminate(patch, spot_mm, initial_c, device, *, rays=1 << 24, seed=595):
    """Central slice of a straight cylinder across a uniform circular beam."""
    p = patch
    width = spot_mm + 1
    dy = 0.25
    ny = round(width / dy)
    pad = (round(width / p.xy) - len(p.x)) // 2
    labels = np.pad(p.labels, ((0, 0), (0, 0), (pad, pad)), mode="edge")
    volume = np.broadcast_to(labels, (len(p.z), ny, labels.shape[-1]))
    grid = Transport(
        volume,
        (p.xy, dy, p.dz),
        [tag.at(595) for tag in p.tags],
        index=p.index,
        bottom=1.0,
        device=device,
    )
    light = grid.shoot(Beam(spot_mm, 1), rays=rays, seed=seed)
    bins = light.quanta.numpy().reshape(light.shape)[
        :, ny // 2 - 2 : ny // 2 + 2, pad : pad + len(p.x)
    ]
    joules = bins.mean(axis=1, keepdims=True) * (light.quantum_j * p.xy / dy)
    mask = labels_for(p, "blood")
    meta = dict(
        wavelength_nm=595,
        rays=rays,
        seed=seed,
        spot_mm=spot_mm,
        pitch_um=1000 * p.xy,
        wall_um=1000 * p.vessels[0].wall_mm,
        so2=p.vessel_so2,
        layers=[(t.name, t.thickness_mm * 1000) for t in p.layers],
        ledger=light.fractions(),
        lumen_j_per_mm=float(joules[mask].sum() / p.xy),
        relative_area=float(
            mask.sum() * p.xy * p.dz / (np.pi * (p.vessels[0].diameter_mm / 2) ** 2)
        ),
    )
    return Slice(p, joules, meta, initial_c, device)


def indicators(row):
    return (
        *(row["directions"] >= n for n in DIRECTIONS),
        row["blood_peak_c"] >= 100.0,
        row["ever_boiled"] >= 0.5,
    )


class Exposure:
    def __init__(self, section, pulse_ms):
        self.section = section
        self.heat = section.solver(100.0)
        self.blood = labels_for(section.patch, "blood").ravel()
        self.pulse_ms = pulse_ms

    def read(self):
        h = self.heat
        omega = h.wall.read().omega[0]
        if omega.size != 16 or not np.isfinite(omega).all():
            raise ArithmeticError("Incomplete or nonfinite wall ring")
        vapor = h.phase.vapor.numpy()[self.blood, 1]
        capacity = h.phase.available.numpy()[self.blood]
        peak = self.section.initial_c + float(h.history.numpy()[self.blood, 0].max())
        return dict(
            directions=int((omega >= 1).sum()),
            min_omega=float(omega.min()),
            blood_peak_c=peak,
            ever_boiled=float((vapor > 0).mean()),
            dried=float((vapor >= capacity).mean()),
            heat_error=h.balance()["relative"],
        )

    def __call__(self, fluence):
        h = self.heat
        h.reset()
        h.wall.reset()
        source = Source(self.section.joules * fluence, self.section.device)
        h.advance(self.pulse_ms * 0.001, bath=INSULATED, light=source)
        h.advance(0.020, bath=INSULATED)
        early = self.read()
        h.advance(0.070, bath=INSULATED)
        return [early, self.read()]


def thresholds(evaluate, tolerance=0.01):
    """Search the same field at both read times, sharing trials across criteria."""
    memo = {}

    def trial(f):
        if f not in memo:
            memo[f] = evaluate(f)
        return memo[f]

    intervals = {str(d): {} for d in DELAYS}
    for j in range(len(DELAYS)):
        for i, name in enumerate(ENDPOINTS):

            def hit(f):
                return indicators(trial(f)[j])[i]

            hi = 16.0
            while not hit(hi) and hi < 256:
                hi *= 2
            if not hit(hi):
                raise ArithmeticError(f"No bracket for {name}")
            lo = 0.0
            while hi - lo > tolerance:
                mid = (lo + hi) / 2
                if hit(mid):
                    hi = mid
                else:
                    lo = mid
            if not lo:
                raise ArithmeticError("Lower bound not tested")
            intervals[str(DELAYS[j])][name] = [lo, hi]
    for j in range(len(DELAYS)):
        events = [indicators(memo[dose][j]) for dose in sorted(memo)]
        for status in zip(*events, strict=True):
            if list(status) != sorted(status):
                raise ArithmeticError("Nonmonotone endpoint")
    bounds = sorted({d for end in intervals.values() for lohi in end.values() for d in lohi})
    return dict(
        brackets=intervals,
        trials=len(memo),
        max_heat_error=max(abs(r["heat_error"]) for pair in memo.values() for r in pair),
        boundary=[dict(fluence=dose, readout=memo[dose]) for dose in bounds],
    )


def calculate(geometry, device):
    section = geometry.illuminate(device)
    for pulse in geometry.pulses_ms:
        tic = time.perf_counter()
        stats = thresholds(Exposure(section, pulse))
        print(
            geometry.study,
            geometry.vessel,
            geometry.lumen_um,
            geometry.depth_um,
            pulse,
            stats["trials"],
            round(time.perf_counter() - tic, 1),
            [
                [round(sum(v) / 2, 2) for v in table.values()]
                for table in stats["brackets"].values()
            ],
            stats["max_heat_error"],
            file=sys.stderr,
            flush=True,
        )
        yield dict(
            experiment=geometry.study,
            lumen_um=geometry.lumen_um,
            depth_um=geometry.depth_um,
            pulse_ms=pulse,
            initial_c=section.initial_c,
            source=section.light,
            **stats,
        )


def publish(g, record):
    """Retain both sides of each crossing, including the actual observable."""
    source = record["source"]
    if not (
        record["experiment"] == g.study
        and record["depth_um"] == g.depth_um
        and record["lumen_um"] == g.lumen_um
        and record["pulse_ms"] in g.pulses_ms
    ):
        raise ValueError("Mismatched section")
    by_dose = {pair["fluence"]: pair["readout"] for pair in record["boundary"]}
    readings = {}
    for j, delay in enumerate(DELAYS):
        endpoints = record["brackets"][str(delay)]
        samples = {}
        for i, name in enumerate(ENDPOINTS):
            lo, hi = endpoints[name]
            before, after = by_dose[lo][j], by_dose[hi][j]
            if indicators(before)[i] or not indicators(after)[i]:
                raise ArithmeticError("Bracket does not straddle endpoint")
            key = (
                "directions"
                if name.startswith("wall")
                else "blood_peak_c"
                if name == "blood_100"
                else "ever_boiled"
            )
            samples[name] = [before[key], after[key]]
        lo, hi = endpoints["wall_16"]
        samples["min_omega_at_wall_16"] = [by_dose[f][j]["min_omega"] for f in (lo, hi)]
        # Peak latent heat in a lumen voxel records exhaustion even if the
        # vapour has condensed by this readout. All cells have equal volume.
        samples["dry_fraction"] = {
            name: [by_dose[f][j]["dried"] for f in bracket] for name, bracket in endpoints.items()
        }
        readings[str(delay)] = samples
    return dict(
        **{k: v for k, v in record.items() if k not in ("source", "boundary")},
        vessel=g.vessel,
        source=dict(source, wavelength_nm=532 if g.study == "vargas" else 595),
        responses=readings,
    )


def report(rows):
    li = observations()
    vargas = {v: {str((lo + hi) // 2): value for lo, hi, value in bins} for v, bins in BINS.items()}
    return dict(
        schema="drillbench.skin-flow/1",
        units=dict(
            fluence="incident J/cm²",
            depth_um="lumen axis from illuminated surface",
            delay_ms="from the end of the pulse",
            dry_fraction="lumen volume ever exhausting all water, at low and high fluence",
        ),
        comparison=dict(
            statistic="natural log of bracket midpoint divided by reference fluence",
            li="nominal ED50 from grouped increasing logistic likelihood, by pulse duration",
            aung="nearest compatible limit, zero log error inside the observed range",
            vargas="uncooled figure 12 ED50 for the diameter bin and vessel type",
            spread="population standard deviation over model conditions, not subjects",
            equal_rms="square root of the equally weighted study mean squares",
        ),
        calculation=dict(
            boiling_c=100,
            wall_directions=16,
            omega=1,
            bracket_width_max=0.01,
            spatial_mean_mm=1,
            transverse_mm=dict(li=0.64, aung=1.28, vargas=0.64),
            boundaries="insulated",
            light_exit_index=1.0,
            dermal_blood=0.0131,
            dermal_so2=0.47,
            rabbit_pigment=0,
        ),
        references=dict(
            li=dict(
                url="https://escholarship.org/uc/item/84z35897",
                tables=[2, 4],
                immediate_events=dict(constriction=1, hemorrhage=15, collagen_damage=5),
                reopened_at_1h=0,
                by_ms=li,
            ),
            aung=dict(
                url="https://doi.org/10.3389/fmed.2026.1917018",
                overlap_in_study=0.2,
                overlap_in_model=0.0,
                signals=[
                    dict(vessel=v, pulse_ms=p, above=lo, at_most=hi)
                    for (v, p), (lo, hi) in EAR_LIMITS.items()
                ],
                measured_fluences={"0.45": [4, 5.5, 8], "1.5": [5.5, 8, 13]},
                inhibition_percent_day14={"5.5": [29.99, 21.46], "8": [36.06, 7.36]},
                pinna="https://pmc.ncbi.nlm.nih.gov/articles/PMC8544166/",
            ),
            vargas=dict(url="https://escholarship.org/uc/item/4wm4h21b", figure=12, ed50=vargas),
        ),
        endpoints=list(ENDPOINTS),
        delays_ms=list(DELAYS),
        rows=rows,
        log_ratios=compare(rows, li, vargas),
    )


def write_table(path, rows):
    """One threshold per line. Dry volume is evaluated on the first hit."""
    header = (
        "experiment",
        "wavelength_nm",
        "vessel",
        "lumen_um",
        "depth_um",
        "pulse_ms",
        "post_ms",
        "endpoint",
        "fluence_J_cm2",
        "dry_volume_percent",
        "last_below_J_cm2",
        "first_above_or_equal_J_cm2",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            for delay, items in row["brackets"].items():
                for name, (lo, hi) in items.items():
                    dry = row["responses"][delay]["dry_fraction"][name][1]
                    writer.writerow(
                        (
                            row["experiment"],
                            row["source"]["wavelength_nm"],
                            row["vessel"],
                            row["lumen_um"],
                            row["depth_um"],
                            row["pulse_ms"],
                            delay,
                            name,
                            (lo + hi) / 2,
                            f"{100 * dry:.6f}",
                            lo,
                            hi,
                        )
                    )


def write(output, rows):
    expected = [
        (g.study, g.vessel, g.lumen_um, g.depth_um, p) for g in geometries() for p in g.pulses_ms
    ]
    got = [
        (r["experiment"], r["vessel"], r["lumen_um"], r["depth_um"], r["pulse_ms"]) for r in rows
    ]
    if got != expected:
        raise ValueError("Expected each predefined cell exactly once in experimental order")
    output.write_text(
        json.dumps(report(rows), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    write_table(output.with_suffix(".csv"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("--output must end in .json, with the corresponding .csv kept beside it")
    rows = [publish(g, r) for g in geometries() for r in calculate(g, args.device)]
    write(args.output, rows)


if __name__ == "__main__":
    main()
