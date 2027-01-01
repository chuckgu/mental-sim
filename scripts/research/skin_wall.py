"""Wall sectors, voxelisation of a known annulus, and ideal thermal maps.

The straight cylinders run through both y faces. No end cap is included
in either volume. A branching tree does not have this analytic volume.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from drillbench.skin import Laser, Layer, Patch, Spray, Vessel
from .skin_fixture import large, pulse


def cylinders():
    data = []
    for pitch, dz in [(0.02, 0.01), (0.01, 0.01), (0.005, 0.005)]:
        for diameter in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
            for dx, depth in [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]:
                x, z = dx * pitch, 0.30 + depth * dz
                v = Vessel(((x, -0.5, z), (x, 0.5, z)), diameter)
                p = Patch(
                    (0.6, 1), (Layer("dermis", 0.60),), (v,), pitch_mm=pitch, dz_mm=dz
                )
                expected = math.pi * (diameter + v.wall_mm) * v.wall_mm * v.length_mm
                estimate = p.wall_counts.sum() * pitch**2 * dz
                data.append(
                    dict(
                        pitch_um=round(pitch * 1000),
                        dz_um=round(dz * 1000),
                        diameter_um=round(1000 * diameter),
                        offset_cells=[dx, depth],
                        cells=p.wall_counts[0].tolist(),
                        exact_mm3=expected,
                        voxel_mm3=float(estimate),
                        relative=float(estimate / expected - 1),
                    )
                )
    return data


def _map(run):
    result = dict(time_s=run.time_s)
    face = run.surface_c()
    result["interface_c"] = float(face[79:81, 79:81].mean())
    for u in (10, 15, 20):
        t = run.surface_c(u)
        ny, nx = t.shape
        middle = t[ny // 2 - 1 : ny // 2 + 1, nx // 2 - 1 : nx // 2 + 1]
        result[f"depth_{u}_um"] = dict(
            mean_center_c=float(middle.mean()),
            low_c=float(t.min()),
            high_c=float(t.max()),
        )
    return result


def network(device):
    skin = large()
    run = Laser(skin, device=device)
    maps = [_map(run)]
    run._spray(Spray(), pulse())
    maps.append(_map(run))
    run.fire(pulse(), 6.0, seed=96000)
    maps.append(_map(run))
    for t in (0.10, 1.05):
        run.wait(t - run.time_s)
        maps.append(_map(run))

    wall = run.damage()["wall"]
    sectors = wall.sectors
    cells, hit = sectors.cells, sectors.fraction_over_one
    counted = np.rint(np.nan_to_num(hit) * cells).astype(int)
    np.testing.assert_allclose(
        sectors.volume_mm3.sum(axis=1), wall.volume_mm3, atol=1e-14
    )
    np.testing.assert_allclose(
        counted.sum(axis=1), wall.fraction_over_one * cells.sum(axis=1), atol=1e-10
    )
    samples = wall.samples
    actual = np.isfinite(samples.omega)
    count = np.zeros((len(skin.segments), 16), int)
    events = np.zeros_like(count)
    np.add.at(count, samples.segment, actual)
    np.add.at(events, samples.segment, samples.omega >= 1.0)
    return dict(
        geometry=dict(
            rings=len(samples.segment), samples=count.tolist(), over_one=events.tolist()
        ),
        incident_j_cm2=pulse().fluence_j_cm2,
        wavelength_nm=run.wavelength_nm,
        start_seed=96000,
        rays=run.rays,
        surface=maps,
        budget=run.balance(),
        segments=[
            dict(branch=i, from_mm=start, to_mm=end) for i, start, end in skin.segments
        ],
        cells=cells.tolist(),
        over_one=counted.tolist(),
        cell_mm3=skin.xy**2 * skin.dz,
        empty=int((cells == 0).sum()),
        all_present=int((cells > 0).all(axis=1).sum()),
        direction_fraction=(counted.sum(axis=0) / cells.sum(axis=0)).tolist(),
    )


def audit(device):
    return dict(wall_um=10, cylinders=cylinders(), tree=network(device))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    data = json.dumps(audit(a.device), indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(data + "\n")
    else:
        print(data)
