"""Grid and merge-schedule audit on an optically flooded straight vessel."""

from dataclasses import replace
from pathlib import Path
import argparse
import json
import numpy as np

from drillbench.skin import Laser, Patch, Resolution, Vessel, Spray, Beam

PROBE = Beam(1, 1)
COOLANT = Spray(diameter_mm=12.0)


def column(
    device,
    *,
    xy=0.02,
    dz=0.01,
    x=0.0,
    z=0.30,
    resolution=Resolution(),
    optical_depth_mm=8.0,
    rays=1 << 21,
):
    # A translation-invariant strip. Two 0.1 mm rings, with external
    # endpoints far enough to avoid rounded caps inside the domain.
    patch = Patch(
        (1.6, 0.2),
        pitch_mm=xy,
        dz_mm=dz,
        vessels=(Vessel(((x, -0.1, z), (x, 0.1, z)), 0.40),),
        optical_depth_mm=optical_depth_mm,
    )
    run = Laser(patch, device=device, resolution=resolution)
    field = run.grid.shoot(PROBE, rays=rays, seed=9821, flood=True, sides="mirror")
    return run, field


def expose(run, field, ms, dose, end_s=0.15):
    run.reset()
    run._spray(COOLANT, PROBE)
    run._resolve()
    run._illuminate(
        replace(
            field,
            incident_j=field.incident_j * dose,
            specular_j=field.specular_j * dose,
            quantum_j=field.quantum_j * dose,
        ),
        ms * 1e-3,
    )
    run.wait(end_s - ms * 1e-3)
    wall = run.damage()["wall"]
    s = wall.samples
    return dict(
        share=float(s.fraction_over_one[0]),
        voxel=float(wall.fraction_over_one[0]),
        minimum=float(np.nanmin(s.omega)),
        complete=int(np.sum(s.by_direction[0] == 1.0)),
        relative=run.balance()["relative"],
    )


def crossing(run, field, ms, key="share", lo=1.0, hi=32.0):
    def enough(f):
        return expose(run, field, ms, f)[key] >= 0.9

    while not enough(hi) and hi < 128:
        hi *= 2
    if enough(lo) or not enough(hi):
        raise ValueError("Wall transition not bracketed")
    while hi - lo > 0.005:
        mid = (lo + hi) * 0.5
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) * 0.5


def schedule(device):
    """Hold both meshes for 150 ms after the pulse as an independent control."""
    out = []
    late = Resolution(vessel_hold_s=0.15, cooldown_s=0.15)
    for z in (0.3, 0.41):
        a, b = [column(device, z=z, resolution=q) for q in (Resolution(), late)]
        if not np.array_equal(a[1].dose_j, b[1].dose_j):
            raise AssertionError("Different sources")
        for ms in (1.5, 6.0, 20.0):
            row = dict(depth_mm=z, pulse_ms=ms)
            for key in ("share", "voxel"):
                before = crossing(*a, ms, key)
                after = crossing(*b, ms, key)
                row[key] = [before, after, before / after - 1]
            out.append(row)
    return out


def surface(device):
    # A known, smooth, laterally uniform test input with the same J/m² on
    # the two meshes; the fine reference does not merge any cells.
    from .skin_response import Source

    times = [
        0.0,
        1.0,
        10.0,
        30.0,
        34.999,
        35.001,
        36.0,
        40.0,
        54.999,
        55.001,
        56.0,
        60.0,
        100.0,
        150.0,
    ]

    def read(dz, grid):
        p = Patch((0.1, 0.1), pitch_mm=0.1, dz_mm=dz)
        r = Laser(p, resolution=grid, device=device)
        r._spray(COOLANT, PROBE)
        z = np.r_[0.0, np.cumsum(r.heat.mesh.dz_mm)]
        absorbed = -np.diff(np.exp(-z / 0.25))[:, None, None]
        r._illuminate(Source(2.0 * (0.1 / 10) ** 2 * absorbed, device), 0.006)
        readings = []
        prev = 0.0
        for t in times:
            r.wait(0.001 * (t - prev))
            prev = t
            readings.append(
                [float(r.surface_c()[0, 0]), float(r.surface_c(15.0)[0, 0])]
            )
        return np.array(readings)

    merged = read(0.01, Resolution())
    reference = read(0.0025, None)
    return dict(
        after_ms=times,
        interface_and_ir_c=merged.tolist(),
        reference_c=reference.tolist(),
        max_error_c=np.max(np.abs(merged - reference), axis=0).tolist(),
    )


def shifts(device):
    rows = []
    for x in (0.0, 0.01, 0.02):
        for z in (0.30, 0.305):
            a = column(device, x=x, z=z)
            rows.append(
                dict(
                    dx_mm=x,
                    z_mm=z,
                    threshold=crossing(*a, 6),
                    by_fluence={str(f): expose(*a, 6, f) for f in (12, 19, 22)},
                )
            )
    return rows


def pitches(device):
    rows = []
    for xy, dz in ((0.02, 0.01), (0.01, 0.01), (0.01, 0.005)):
        a = column(device, xy=xy, dz=dz, rays=1 << 22)
        rows.append(
            dict(
                xy_mm=xy,
                dz_mm=dz,
                threshold=crossing(*a, 6),
                by_fluence={str(f): expose(*a, 6, f) for f in (12, 19, 22)},
            )
        )
    return rows


def reach(device):
    result = []
    for depth in (2.0, 6.0, 8.0):
        _, field = column(device, optical_depth_mm=depth, rays=1 << 22)
        result.append(
            dict(
                depth_mm=depth,
                optical=field.fractions(),
                epidermis_j=float(field.epidermis_j.sum()),
                vessel_j=float(field.vessel_j.sum()),
            )
        )
    return result


def bright(device):
    """The training fixture in which unconstrained splitting exhausted its budget."""
    from .skin_fixture import tree

    p = Patch((16.0, 16.0), pitch_mm=0.02, dz_mm=0.01, vessels=tree(), melanin=0.02)
    r = Laser(p, device=device)
    pulse = r.fire(Beam(7.0, 6.0), 6.0, Spray())
    r.wait(1.0 - 0.006)
    return dict(
        size_mm=[16.0, 16.0],
        diameter_mm=7.0,
        melanin=0.02,
        network_mm=p.length_mm,
        rays=r.rays,
        queue=r.grid.population,
        splits=r.grid.split_count,
        heat=r.balance(),
        optical=pulse.light.fractions(),
    )


def audit(device):
    return dict(
        seed=9821,
        bright=bright(device),
        schedule=schedule(device),
        surface=surface(device),
        shifts=shifts(device),
        pitches=pitches(device),
        reach=reach(device),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(audit(args.device), indent=2, allow_nan=False) + "\n"
    )
