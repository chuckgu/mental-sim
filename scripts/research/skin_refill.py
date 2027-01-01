"""Paired optical and thermal controls for an externally requested blood exchange.

The pictures follow the beam axis. The two ROIs are cut from the
same photo, over distinct lumens in the same irradiated disk. A second
control reuses the second shot's exact absorbed field without any residual
temperature, isolating the thermal contribution to wall reheating.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from drillbench.skin import Beam, Boundary, Laser, Patch, Vessel
from .skin_spectrum import KNOTS, lab


CENTRES = (-1.0, 1.0)
BEAM = Beam(5.0, 5.0)
PULSE_MS = 6.0
SEED = 104
CAMERA_SEED = 5700


def picture(sim, rays):
    r = sim.picture(KNOTS, rays=rays, seed=CAMERA_SEED)
    ny, nx = r.diffuse.shape[1:]
    x = (np.arange(nx) + 0.5 - nx / 2) * r.pixel_mm[0]
    y = (np.arange(ny) + 0.5 - ny / 2) * r.pixel_mm[1]
    regions = []
    for centre in CENTRES:
        select = (abs(x - centre) < 0.14)[None, :] & (abs(y) < 1.2)[:, None]
        bands = r.diffuse[:, select].mean(axis=1)
        regions.append(dict(diffuse=bands.tolist(), lab=lab(bands).tolist()))
    return regions


def wall(sim):
    # Use the current pulse-end temperature, never the cumulative peak
    # left by the previous pulse. Mean over the 16 directions and the
    # rings under the same 2.4 mm of vessel as the camera.
    sites = sim.damage()["wall"].samples
    middle = np.abs(sites.xyz_mm[:, 0, 1]) < 1.2
    return float(np.mean(sites.temperature_c[middle], dtype=float))


def experiment(device, rays, camera_rays):
    patch = Patch(
        (8, 8),
        pitch_mm=0.02,
        dz_mm=0.01,
        melanin=0.02,
        vessels=tuple(Vessel(((x, -3, 0.30), (x, 3, 0.30)), 0.25) for x in CENTRES),
    )
    sim = Laser(patch, device=device, rays=rays, air=Boundary(10, 33))
    selected = np.array([i == 0 for i, _, _ in patch.segments])
    photos = dict(fresh=picture(sim, camera_rays))
    records = []
    for gap in (1, 10):
        sim.reset()
        sim.fire(BEAM, PULSE_MS, seed=SEED)
        fresh = wall(sim)
        sim.wait(gap)
        first = sim.damage()
        if gap == 1:
            photos["exposed"] = picture(sim, camera_rays)
            sim.refill(selected)
            photos["left_only"] = picture(sim, camera_rays)
            sim.refill(~selected)
        else:
            sim.refill(np.ones_like(selected))
        after = sim.damage()
        for field in ("temperature_c", "omega", "by_direction", "peak_c"):
            np.testing.assert_array_equal(
                getattr(first["wall"].samples, field), getattr(after["wall"].samples, field)
            )
        np.testing.assert_array_equal(after["blood"].temperature_c, 33)
        exchanged = sim.balance()
        second = sim.fire(BEAM, PULSE_MS, seed=SEED)
        second_c = wall(sim)
        final = sim.balance()
        # Replay the exact deposited joules. reset() neither regenerates
        # nor overwrites the photon tally returned by fire().
        sim.reset()
        sim._illuminate(second.light, PULSE_MS * 1e-3)
        cold_c = wall(sim)
        cold = sim.balance()
        records.append(
            dict(
                gap_s=gap,
                lumen_before=first["blood"].fraction_over_one.tolist(),
                lumen_after=after["blood"].fraction_over_one.tolist(),
                wall_before=first["wall"].samples.fraction_over_one.tolist(),
                wall_after=after["wall"].samples.fraction_over_one.tolist(),
                fresh_c=fresh,
                second_c=second_c,
                cold_replay_c=cold_c,
                excess_c=second_c - fresh,
                residual_heat_c=second_c - cold_c,
                optical_change_c=cold_c - fresh,
                post_refill=exchanged,
                after_second=final,
                replay=cold,
            )
        )
    return dict(
        name="drillbench.skin-refill/1",
        patch_mm=[8, 8],
        lateral_mm=patch.xy,
        axial_mm=patch.dz,
        melanin=0.02,
        centres_mm=CENTRES,
        lumen_mm=0.25,
        depth_mm=0.3,
        roi_mm=[0.28, 2.4],
        wavelength_nm=595,
        diameter_mm=BEAM.diameter_mm,
        fluence_j_cm2=BEAM.fluence_j_cm2,
        pulse_ms=PULSE_MS,
        air_w_m2k=10,
        bath_c=33,
        blood_c=33,
        rays=rays,
        seed=SEED,
        camera_rays_per_band=camera_rays,
        camera_seed=CAMERA_SEED,
        bands_nm=KNOTS,
        pictures=photos,
        wall_pulse_end=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rays", type=int, default=6 << 20)
    parser.add_argument("--camera-rays", type=int, default=16 << 20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = experiment(args.device, args.rays, args.camera_rays)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
