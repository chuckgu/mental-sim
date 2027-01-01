"""A synthetic reflectance pair and a separate test of cryogen alignment.

The export is a direct array rendering of the simulated exit spectra.
Geometry defines only the regions used to measure contrast afterwards.
No external pictures, tissue-ID colours or post-treatment annotations.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from drillbench.skin import Beam, Laser, Patch, Spray, Vessel
from drillbench.skin.materials import BULK
from drillbench.skin.reflectance import KNOTS, Reflectance
from .skin_fixture import large, pulse as task_beam


def face():
    tubes = (
        Vessel(((-1.2, -3.0, 0.235), (-1.2, 3.0, 0.235)), 0.22),
        Vessel(((1.2, -3.0, 0.50), (1.2, 3.0, 0.50)), 0.22),
    )

    def pigment(x, y):
        return 0.040 + 0.132 * (x * x + y * y < 0.45**2)

    return Patch((6.0, 6.0), pitch_mm=0.025, dz_mm=0.01, melanin=pigment, vessels=tubes)


def collect(run, rays, samples):
    before = run.time_s, run.shots, run.balance()
    start = perf_counter()
    bands = []
    ledgers = []
    for i in range(samples):
        photo = run.picture(KNOTS, rays=rays, seed=1931 + i * len(KNOTS))
        bands.append(photo.diffuse)
        ledgers.extend(photo.energy)
    elapsed = perf_counter() - start
    if before != (run.time_s, run.shots, run.balance()):
        raise ArithmeticError("A virtual probe changed the exposure history")
    image = Reflectance(
        KNOTS, photo.pixel_mm, np.mean(bands, axis=0), photo.specular, tuple(ledgers)
    )
    return image, elapsed


def observe(run, rays, samples):
    image, elapsed = collect(run, rays, samples)
    n = image.rgb.shape[0]
    x, y = np.meshgrid(
        (np.arange(n) + 0.5 - n / 2) * image.pixel_mm[0],
        (np.arange(n) + 0.5 - n / 2) * image.pixel_mm[1],
    )

    def measure(mask):
        rgb = image.rgb[mask].mean(axis=0)
        return dict(
            rgb=rgb.tolist(),
            spread=float(np.ptp(rgb)),
            green=float(image.diffuse[KNOTS.index(550)][mask].mean()),
        )

    stats = dict(
        spot=measure(x * x + y * y < 0.35**2),
        elapsed_s=elapsed,
        maximum_residual=max(v["error"] for v in image.energy),
    )
    for label, position in (("near", -1.2), ("deep", 1.2)):
        lateral = abs(x - position)
        stripe = measure((lateral < 0.10) & (abs(y) < 0.9))
        flank = measure((lateral > 0.35) & (lateral < 0.55) & (abs(y) < 0.9))
        stripe["contrast_550"] = 1 - stripe["green"] / flank["green"]
        stats[label] = stripe
    return stats, image.rgb


def export(path, left, right, scale):
    if path is None:
        return
    from PIL import Image

    blank = np.full((len(left), 3, 3), 255, np.uint8)
    pixels = np.concatenate((left, blank, right), axis=1)
    # Replicate pixels for display. No interpolation or colour mask.
    Image.fromarray(pixels.repeat(scale, axis=0).repeat(scale, axis=1)).save(path)


def pair(device, path=None, rays=8 << 20, samples=4):
    p = face()
    run = Laser(p, device=device)
    before, left = observe(run, rays, samples)
    pulse = run.fire(Beam(4.5, 6.0), 6.0, Spray())
    run.wait(0.10)
    report = run.damage()
    after, right = observe(run, rays, samples)
    export(path, left, right, 3)
    # Attribute a colour change by freezing each optical response in
    # turn. Thermal coefficients, photon seeds and fields stay fixed.
    controls = {}
    for region, fixed in (("vessel", {"blood", "wall"}), ("spot", {"epidermis"})):
        patch = face()
        patch.tags = [
            replace(t, optical=lambda nm, tag=t: tag.at(nm)) if t.name in fixed else t
            for t in patch.tags
        ]
        test = Laser(patch, device=device)
        test.fire(Beam(4.5, 6.0), 6.0, Spray())
        test.wait(0.10)
        if not np.array_equal(
            test.heat.state(), run.heat.state()
        ) or not np.array_equal(
            test.nest.fine.history.numpy(), run.nest.fine.history.numpy()
        ):
            raise ArithmeticError("Optical readout control changed thermal history")
        controls[region], _ = observe(test, rays, samples)

    return dict(
        width_mm=6,
        fixed_optics=controls,
        exposure_ms=6,
        fluence_j_cm2=6,
        nm=KNOTS,
        rays_per_band=rays,
        repeats=samples,
        pixel_mm=pulse.light.pixels_mm,
        pre=before,
        post=after,
        energy=run.balance(),
        peak_c={k: float(v.peak_c.max()) for k, v in report.items()},
        altered_fraction={
            k: float(np.average(v.mean_conversion, weights=v.volume_mm3))
            for k, v in report.items()
        },
    )


def network(device, path, rays=8 << 20, samples=16):
    """What a controller sees at the first 0.1 s tick on the 16 mm patch."""
    run = Laser(large(), device=device)

    def read():
        # Match the total packet budget. The quick renderings do not
        # share any source seeds with the high-count reference bands.
        start = perf_counter()
        quick = run.picture(seed=3000)
        elapsed = perf_counter() - start
        broad_count = run.rays * len(quick.wavelengths_nm) // (32 * len(KNOTS)) * 32
        start = perf_counter()
        broad = run.picture(KNOTS, rays=broad_count, seed=3100)
        broad_s = perf_counter() - start
        unpaired = run.picture(seed=3000, paired=False)
        independent = run.picture(seed=3030 + 32 * run.shots)
        photo, duration = collect(run, rays, samples)
        keep = [KNOTS.index(w) for w in quick.wavelengths_nm]
        subset = Reflectance(
            quick.wavelengths_nm,
            photo.pixel_mm,
            photo.diffuse[keep],
            photo.specular,
            (),
        )
        return (photo, subset, quick, broad, unpaired, independent), dict(
            independent_seed=independent.seed,
            clock_s=run.time_s,
            preview_s=elapsed,
            preview_bands=quick.wavelengths_nm,
            preview_rays=run.rays,
            broad_s=broad_s,
            broad_rays=broad_count,
            full_s=duration,
            pixel_mm=photo.pixel_mm,
            maximum_residual=max(
                v["error"]
                for v in (
                    *quick.energy,
                    *broad.energy,
                    *photo.energy,
                    *unpaired.energy,
                    *independent.energy,
                )
            ),
        )

    left, before = read()
    run.fire(task_beam(), 6, Spray())
    run.wait(0.1 - run.time_s)
    right, after = read()
    export(path, left[0].rgb, right[0].rgb, 2)

    def mae(a, b):
        return float(np.abs(a - b).mean())

    comparisons = []
    for width in (1, 2, 4, 8):
        # Collect watts over a larger pixel before applying D65 and sRGB.
        cold, hot = (
            np.array([x.integrated(width).rgb for x in group], float)
            for group in (left, right)
        )
        change = hot - cold
        comparisons.append(
            dict(
                pixel_mm=width * left[0].pixel_mm[0],
                mean_abs_change=float(np.abs(change[0]).mean()),
                post_bands_only=mae(hot[1], hot[0]),
                post_fewer_photons=mae(hot[2], hot[1]),
                post_preview=mae(hot[2], hot[0]),
                post_broad=mae(hot[3], hot[0]),
                change_preview=mae(change[2], change[0]),
                change_broad=mae(change[3], change[0]),
                change_without_shared_bounds=mae(change[4], change[0]),
                change_independent=mae(change[5], change[0]),
            )
        )
    return dict(
        nm=KNOTS,
        rays_per_band=rays,
        repeats=samples,
        pre=before,
        post=after,
        rgb_mae=comparisons,
        energy=run.balance(),
    )


def missed(beam, spray):
    """Uncovered fraction of an elliptic spot by quadrature in beam axes."""
    major, minor = beam.ellipse_mm
    a, b = np.linalg.norm(major), np.linalg.norm(minor)
    d = spray.center(beam) - beam.center_mm
    dx, dy = d @ (major / a), d @ (minor / b)
    x = np.linspace(-a, a, 100001)
    y = b * np.sqrt(np.maximum(0, 1 - (x / a) ** 2))
    extent = np.sqrt(np.maximum(0, (spray.width() / 2) ** 2 - (x - dx) ** 2))
    height = np.maximum(0, np.minimum(y, dy + extent) - np.maximum(-y, dy - extent))
    return float(1 - height.sum() / (2 * y.sum()))


def alignment(device):
    rows = []
    for angle, shift in ((0.0, 0.0), (6.0, 0.0), (0.0, 2.0), (0.0, 3.0)):
        beam = Beam(18.0, 1.0, tilt_deg=angle)
        spray = Spray(duration_ms=50.0, offset_mm=(shift, 0.0))
        rows.append(
            dict(
                degrees=angle,
                offset_mm=shift,
                center_mm=spray.center(beam).tolist(),
                uncovered=missed(beam, spray),
            )
        )
    # Counterfactual in the same beam. Only the coolant is moved.
    return dict(
        diameter_mm=[Spray(duration_ms=t).width() for t in (20, 50, 80)],
        paper_geometry=rows,
        thermal_pair=_cooled(device),
        bulk_pair=_cooled(device, bulk=True),
    )


def _cooled(device, *, bulk=False):
    # Apply both kinetic laws to the same beam and cooling conditions.
    patch = Patch((16.0, 16.0), pitch_mm=0.025, dz_mm=0.01)
    if bulk:
        patch.tags = [
            replace(t, thermal=replace(t.thermal, kinetics=BULK))
            if t.name in ("epidermis", "dermis")
            else t
            for t in patch.tags
        ]
    run = Laser(patch, device=device)
    responses = []
    beam = Beam(10.0, 6.0, tilt_deg=6.0)
    for center in ((0.0, 0.0), None):
        run.reset()
        spray = Spray(center_mm=center)
        event = run.fire(beam, 6.0, spray)
        run.wait(0.1)
        mask = run.damage()["epidermis"]
        responses.append(
            dict(
                center_mm=spray.center(beam).tolist(),
                uncovered=missed(beam, spray),
                peak_c=float(mask.peak_c.max()),
                min_c=float(mask.minimum_c.min()),
                fraction_over_one=float(mask.fraction_over_one.mean()),
                max_omega=float(mask.max_omega.max()),
                tiles_over_half=int((mask.fraction_over_one >= 0.5).sum()),
                # Report the older single-voxel count only as a diagnostic.
                tiles_any_voxel=int((mask.max_omega >= 1.0).sum()),
                absorbed_j=event.light.absorbed_j,
                relative=run.balance()["relative"],
            )
        )
    return responses


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--image", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--network-image", type=Path, help="Also render the 16 mm task patch"
    )
    a = p.parse_args()
    data = dict(spray=alignment(a.device), pair=pair(a.device, a.image))
    if a.network_image is not None:
        data["network"] = network(a.device, a.network_image)
    result = json.dumps(
        data,
        indent=2,
        allow_nan=False,
    )
    if a.output:
        a.output.write_text(result + "\n")
    else:
        print(result)
