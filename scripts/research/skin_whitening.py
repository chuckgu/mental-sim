"""White-light check after a ruby pulse, independent of the thermal endpoint.

Hold the 100 µm optical depth model and the two spot diameters fixed.
The observer integrates diffuse exit energy over the central half diameter.
No patient images or optical colour edits are used. Values are model probes.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from drillbench.skin import Beam, Bubbles, Laser, Patch
from drillbench.skin.materials import pigment_cm
from drillbench.skin.reflectance import KNOTS
from .skin_spectrum import lightness
from .skin_view import export

EXPOSURES = (2.8, *range(4, 51, 2))
POPULATIONS = (
    Bubbles(),
    None,
    Bubbles(0.25),
    Bubbles(1.0),
    Bubbles(0.5, 0.002),
    Bubbles(0.5, 0.05),
)
TRIGGER = 3.0
PHOTO_RAYS = 1 << 20
PULSE_RAYS = 8 << 20


def skin(mu_m):
    # Norvang's equivalent homogeneous 100 µm pigment distribution.
    return Patch(
        (8.0, 8.0),
        pitch_mm=0.05,
        dz_mm=0.01,
        epidermis_mm=0.10,
        melanin=mu_m / 100.0 / pigment_cm(694),
        basal_ratio=1.0,
        dermal_blood=0.006,
    )


def observe(run, diameter, seed, rays):
    image = run.picture(KNOTS, seed=seed, rays=rays)
    ny, nx = image.diffuse.shape[1:]
    x = (np.arange(nx) + 0.5 - nx / 2) * image.pixel_mm[0]
    y = (np.arange(ny) + 0.5 - ny / 2) * image.pixel_mm[1]
    middle = y[:, None] ** 2 + x**2 <= (diameter / 4) ** 2
    bands = np.mean(image.diffuse[:, middle], axis=1)
    return dict(
        lstar=lightness(bands),
        error=max(v["error"] for v in image.energy),
    ), image


def exposure(run, diameter, fluence, seed, rays, before, source):
    # A fresh cold initial state for every fluence. Geometry and optical
    # coefficients stay fixed within one pulse, so the same packet counts
    # can be scaled exactly. Reintegrate the nonlinear heat at each dose.
    run.reset()
    light = replace(
        source,
        incident_j=source.incident_j * fluence,
        specular_j=source.specular_j * fluence,
        quantum_j=source.quantum_j * fluence,
    )
    run._illuminate(light, 0.0005)
    after, image = observe(run, diameter, seed, rays)
    epi = run.damage()["epidermis"]
    return dict(
        fluence_j_cm2=fluence,
        post_lstar=after["lstar"],
        change=after["lstar"] - before["lstar"],
        heat_error=run.balance()["relative"],
        optical_error=max(light.fractions()["error"], after["error"], before["error"]),
        vapor_mg=float(epi.vapor_mg.sum()),
        boiled_mm3=float(np.sum(epi.fraction_at_boiling * epi.volume_mm3)),
        dried_mm3=float(np.sum(epi.fraction_dried * epi.volume_mm3)),
    ), image


def series(
    patch,
    diameter,
    device,
    *,
    bubbles=Bubbles(),
    fluences=EXPOSURES,
    i=0,
    rays=PHOTO_RAYS,
    image=None,
):
    run = Laser(
        patch, wavelength_nm=694, device=device, bubbles=bubbles, rays=PULSE_RAYS
    )
    seed, pulse_seed = 7100 + i * 100, 9700 + i
    before, left = observe(run, diameter, seed, rays)
    source = run._optics(694).shoot(
        Beam(diameter, 1.0), rays=PULSE_RAYS, seed=pulse_seed, sides=run.sides
    )
    trials = []
    for f in fluences:
        row, right = exposure(run, diameter, f, seed, rays, before, source)
        trials.append(row)
        if image is not None:
            export(image, left.rgb, right.rgb, 2)
    crossed = next((r["fluence_j_cm2"] for r in trials if r["change"] >= TRIGGER), None)
    return dict(
        seed=seed,
        pulse_seed=pulse_seed,
        photo_rays=rays,
        radius_um=bubbles.radius_um if bubbles else None,
        void_fraction=bubbles.fraction if bubbles else 0.0,
        pre_lstar=before["lstar"],
        first_j_cm2=crossed,
        trials=trials,
    )


def brackets(data):
    # Re-test a neighbourhood with independent pulse and camera seeds.
    # If there is no crossing, re-test the largest change and the last point.
    rows = data["trials"]
    first = data["first_j_cm2"]
    if first is None:
        return sorted(
            {
                max(rows, key=lambda r: r["change"])["fluence_j_cm2"],
                rows[-1]["fluence_j_cm2"],
            }
        )
    i = next(i for i, r in enumerate(rows) if r["fluence_j_cm2"] == first)
    return [r["fluence_j_cm2"] for r in rows[max(0, i - 1) : i + 2]]


def run(device, image=None):
    groups = []
    for label, mu, reference in (("covered", 360, 41), ("exposed", 770, 21)):
        patch = skin(mu)
        for diameter in (2, 5):
            print(label, diameter, "mm", flush=True)
            scan = series(patch, diameter, device)
            check = [
                series(
                    patch,
                    diameter,
                    device,
                    fluences=brackets(scan),
                    i=i,
                    rays=2 * PHOTO_RAYS,
                )
                for i in (1, 2, 3)
            ]
            sensitivity = []
            for population in POPULATIONS:
                # Same photon seeds, heat history and geometry. Only the
                # optical properties of the residual voids change.
                save = (
                    image
                    if label == "exposed" and diameter == 5 and population == Bubbles()
                    else None
                )
                sensitivity.append(
                    series(
                        patch,
                        diameter,
                        device,
                        bubbles=population,
                        fluences=(reference,),
                        rays=4 * PHOTO_RAYS,
                        image=save,
                    )
                )
            groups.append(
                dict(
                    group=label,
                    coefficient_m=mu,
                    diameter_mm=diameter,
                    scan=scan,
                    check=check,
                    sensitivity=sensitivity,
                )
            )
            print("Done", label, diameter, "mm", flush=True)
    return dict(
        wavelength_nm=694,
        pulse_ms=0.5,
        elapsed_from_pulse_end_ms=0,
        surface_mm=8,
        epidermis_mm=0.10,
        pulse_rays=PULSE_RAYS,
        bands_nm=KNOTS,
        threshold_delta_lstar=TRIGGER,
        pupil_diameter_fraction=0.5,
        groups=groups,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--image", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    a.output.write_text(
        json.dumps(run(a.device, a.image), indent=2, allow_nan=False) + "\n"
    )
