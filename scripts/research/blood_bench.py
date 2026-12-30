"""Synthetic wound controls, independently integrated rates and optical units."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
import math
import numpy as np

from drillbench.studio.blood import Blood
from drillbench.studio.blood_optics import (
    ABSORPTION_MM,
    REDUCED_MM,
    BANDS_NM,
    RGB,
    beer,
)
from drillbench.studio.current import Boundary
from drillbench.studio.hydraulics import Supply
from drillbench.studio.pressure_flow import PressureFlow, ENGINE
from drillbench.studio.wound import Lesion, Wound


def absorption(text):
    """Parse Prahl's original table locally, returning three means only."""
    rows = {}
    for line in text.splitlines():
        row = line.split()
        if len(row) == 3 and row[0].isdigit() and 440 <= int(row[0]) <= 640:
            w = int(row[0])
            if w in rows:
                raise ValueError("Duplicate wavelength")
            rows[w] = (
                math.log(10)
                * 140
                / 64500
                / 10
                * (0.7 * float(row[1]) + 0.3 * float(row[2]))
            )
    means = [float(np.mean([rows[w] for w in range(a, b + 1, 2)])) for a, b in BANDS_NM]
    if tuple(round(v, 1) for v in means) != ABSORPTION_MM:
        raise ValueError("Source no longer agrees with the transfer profile")
    return means


def optics(text):
    return dict(
        order=RGB,
        bands_nm=BANDS_NM,
        hb_g_l=140,
        saturation=0.7,
        absorption_mm=absorption(text),
        rounded_mm=ABSORPTION_MM,
        reduced_mm=REDUCED_MM,
        length_mm=9.3,
        total_ml_min=200,
        mixed=[
            dict(
                blood_ml_min=q,
                reduced_mm=r,
                rgb=beer(9.3 * q / 200, reduced=r).tolist(),
            )
            for q in (0.0, 0.5, 2.0)
            for r in (1.2, 1.3, 1.4, 4.3)
        ],
    )


def notch(f):
    x, y, z = f.box.xyz
    stock = (abs(x) < 4) & (abs(y) < 5) & (z < 0) & (z > -6)
    tissue = stock & (z < -1.8) & (z > -4.2)

    def cut(edge):
        return stock & ~((x < edge) & (x > -0.5) & (abs(y) < 1) & (z > -4))

    return stock, tissue, cut


POSE = Boundary(tip=(0, 0, 17), mouth=(2.4, 0, 0.8), irrigation=0.0)


def steady():
    f = PressureFlow()
    a, b, cut = notch(f)
    results = []
    for ps in (8.3, 28.0, 49.1):
        for k in (3e-5, 1.0e-4, 3e-4):
            w = Wound(f, a, b, Lesion(ps, k))
            for edge in (1.0, 1.5):
                f.geometry(cut(edge), POSE, sources=w)
                for h, v in [(50, None), (50, -80), (60, None), (80, None)]:
                    r = f.circuit.steady(
                        Supply(h, v), w.model, open_fraction=f.open_fraction
                    )
                    results.append(
                        dict(
                            source_mmhg=ps,
                            k=k,
                            lumen=w.lumen,
                            area_mm2=w.area_mm2,
                            height_cm=h,
                            vacuum_mmhg=v,
                            pressure_mmhg=r.pressure_mmhg,
                            wall_ml_min=r.wall,
                            vein_ml_min=r.vein,
                        )
                    )
    return results


def transient(ps):
    """Two cuts, then suction and reversal. No particles or moving cutter."""
    f = PressureFlow()
    a, b, cut = notch(f)
    w = Wound(f, a, b, Lesion(ps))
    blood = Blood(f)
    stages = []
    released = 0.0
    peak_error = 0.0
    for edge, vac, ms in (
        (None, None, 50),
        (1.0, None, 100),
        (1.5, None, 100),
        (1.5, -80.0, 400),
        (1.5, None, 350),
    ):
        f.geometry(a if edge is None else cut(edge), POSE, sources=w)
        for _ in range(ms):
            r = f.drive(Supply(vacuum_mmhg=vac), w.model)
            blood.advance(r.dt_s)
            released += r.blood * r.dt_s / 60
            peak_error = max(peak_error, f.flux_error)
        h = blood.report()
        stages.append(
            dict(
                elapsed_s=f.steps * 0.001,
                edge_mm=edge,
                vacuum_mmhg=vac,
                pressure_mmhg=f.pressure,
                area_mm2=w.area_mm2,
                lumen=w.lumen,
                blood_ml_min=r.blood,
                ledger=asdict(h),
                relative=h.relative,
                issued_ml=released,
            )
        )
    dosing = abs(released - h.released_ml) / max(released, 1.0e-15)
    if max(peak_error, dosing, h.relative, h.volume_error) > 1e-6:
        raise RuntimeError("Transport and independent rate integral disagree")
    return dict(
        source_mmhg=ps,
        max_flux_error=peak_error,
        dosing_relative=dosing,
        skipped=f.skipped,
        steps=f.steps,
        peak_substeps=blood.peak_substeps,
        trace=stages,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--prahl", type=Path, required=True, help="Prahl hemoglobin summary.html"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists")
    data = dict(
        engine=ENGINE,
        optics=optics(args.prahl.read_text()),
        steady=steady(),
        transients=[],
    )
    for ps in (8.3, 28.0, 49.1):
        result = transient(ps)
        data["transients"].append(result)
        print(ps, result["trace"][-1], flush=True)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
