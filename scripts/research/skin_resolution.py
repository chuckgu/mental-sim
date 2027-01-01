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
    regions = run.damage()
    wall = regions["wall"]
    s = wall.samples
    return dict(
        share=float(s.fraction_over_one[0]),
        voxel=float(wall.fraction_over_one[0]),
        minimum=float(np.nanmin(s.omega)),
        complete=int(np.sum(s.by_direction[0] == 1.0)),
        blood_dried=float(regions["blood"].fraction_dried[0]),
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
                    by_fluence={
                        str(f): expose(*a, 6, f) for f in (12, 19, 22, 30, 32, 34, 38)
                    },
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
                by_fluence={
                    str(f): expose(*a, 6, f) for f in (12, 19, 22, 30, 32, 34, 38)
                },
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


def projected_reads(device):
    """One fixed field, four placements of a virtual 20 x 10 micrometre grid.

    Keep the same exposure and tube. Average along the invariant axis before
    the heat solve, then average the temperatures with heat-capacity weights in
    each virtual voxel and interpolate at the same mid-wall points as usual.
    """
    from drillbench.skin.heat import Heat, Mesh
    from drillbench.skin.materials import WALL
    from .skin_response import record, Source

    pitch, dz, diameter, dose = 0.005, 0.0025, 0.40, 34.0
    p = Patch(
        (1.6, 0.2),
        pitch_mm=pitch,
        dz_mm=dz,
        vessels=(Vessel(((0, -0.1, 0.30), (0, 0.1, 0.30)), diameter),),
    )
    grid = p.medium(595, device=device)
    light = grid.shoot(PROBE, rays=1 << 23, seed=9821, flood=True, sides="mirror")
    labels = p.labels[:, :1, :]

    def data(attribute):
        return np.array(
            [getattr(tag.thermal, attribute) for tag in p.tags], np.float32
        )[labels]

    m = Mesh(
        data("k"), data("capacity"), pitch, np.full(len(p.z), dz), data("water_kg_m3")
    )
    source = Source(dose * light.dose_j.mean(axis=1, keepdims=True), device)
    heat = Heat(m, device=device, boiling_c=100.0)
    heat.advance(0.03, bath=COOLANT.spray)
    heat.advance(0.02, bath=COOLANT.pool)

    # A coarse centre interpolates from two neighbours on each axis.
    # Replace each such neighbour by its 4 x 4 fine cell support.
    def neighbours(x, block, shift):
        s = (x - shift) / block - 0.5
        i = int(np.floor(s))
        return [
            (
                slice(int(shift + j * block), int(shift + (j + 1) * block)),
                1 - abs(j - s),
            )
            for j in (i, i + 1)
        ]

    size = m.k.shape
    variants = [(1, 0, 0), (4, 0, 0), (4, 2, 0), (4, 0, 2), (4, 2, 2)]
    weights = np.zeros((len(variants), 16, size[0], size[2]), np.float32)
    radius = (diameter + p.vessels[0].wall_mm) / 2
    for j, (block, dx, dh) in enumerate(variants):
        for i, phi in enumerate(np.arange(16) * np.pi / 8):
            x, z = 0.8 - radius * np.sin(phi), 0.30 - radius * np.cos(phi)
            for ix, wx in neighbours(x / pitch, block, dx):
                for iz, wz in neighbours(z / dz, block, dh):
                    c = m.c[iz, 0, ix]
                    weights[j, i, iz, ix] = wx * wz * c / c.sum()
    w = weights.reshape(len(variants) * 16, -1)
    sel = np.flatnonzero(w.max(axis=0) > 0)
    w = w[:, sel].astype(float)
    np.testing.assert_allclose(w.sum(axis=1), 1, atol=2e-7)
    omega = np.zeros(len(w))
    for seconds, power in ((0.006, source), (0.150, None)):
        temps, dt = record(heat, seconds, COOLANT.pool, sel, power)
        omega += dt @ WALL.rate(temps @ w.T)
    rows = [
        dict(
            xy_um=block * pitch * 1000,
            dz_um=block * dz * 1000,
            offset_um=[dx * pitch * 1000, dh * dz * 1000],
            omega=values.tolist(),
            complete=int((values >= 1).sum()),
        )
        for (block, dx, dh), values in zip(variants, omega.reshape(-1, 16))
    ]
    return dict(
        wavelength_nm=595,
        fluence_j_cm2=dose,
        rays=light.rays,
        observations=rows,
        heat_error=heat.balance()["relative"],
        photon_error=light.fractions()["error"],
    )


def sample_shifts(device, *, xy, dz, rays):
    """Change either pitch or photon count at the same wall transition."""
    rows = []
    for x in (0.0, xy / 2, xy):
        for z in (0.30, 0.30 + dz / 2):
            a = column(device, xy=xy, dz=dz, x=x, z=z, rays=rays)
            rows.append(dict(dx_mm=x, z_mm=z, rays=rays, at_34=expose(*a, 6, 34)))
    return rows


def audit(device):
    return dict(
        seed=9821,
        bright=bright(device),
        schedule=schedule(device),
        surface=surface(device),
        shifts=shifts(device),
        pitches=pitches(device),
        observer_only=projected_reads(device),
        fine_shifts=sample_shifts(device, xy=0.01, dz=0.005, rays=1 << 22),
        dense_shifts=sample_shifts(device, xy=0.02, dz=0.01, rays=1 << 25),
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
