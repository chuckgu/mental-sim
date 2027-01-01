"""Compare two endpoints at 755 nm without fitting the photographic scores.

The paper's K limits the frequency of unacceptable photographic findings
below a predicted exposure limit. K* scales the fluence at which half the
simulated epidermis reaches Ω >= 1. A ratio of the two does not estimate
relative skin tolerance or a population median injury threshold.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import json
import sys
import numpy as np
from drillbench.skin import Beam, Patch, Spray, Laser

DIAGNOSTIC = Beam(8.0, 6.0)
CSC = Spray(duration_ms=50.0, delay_ms=30.0)
BASELINE_C = 31.4  # Verkruysse et al., discussion, mean of measurements
SIZE = 16
MID = slice(SIZE // 2 - 1, SIZE // 2 + 1)
# The 3–5 µm camera band is not a sampling depth. Keep the simulator's
# 15 µm reading and also test the full-band InSb approximation in
# Majaron et al., 2002, doi:10.1088/0031-9155/47/11/307, sections 2.2, 3.
DEPTHS_UM = (15.0, 1000 / 22.0)


def roi(image):
    """Average over a centred 3 by 3.5 mm rectangle, including edge pixels."""

    def weights(n, length):
        a = (np.arange(n) - n / 2) * 0.1
        return (
            np.maximum(0, np.minimum(a + 0.1, length / 2) - np.maximum(a, -length / 2))
            / length
        )

    ny, nx = image.shape
    return float(weights(ny, 3.0) @ image @ weights(nx, 3.5))


def diagnostic(run, seed):
    run.reset()
    before = [run.surface_c(depth_um=d) for d in DEPTHS_UM]

    def sample():
        return [
            roi(run.surface_c(depth_um=d) - initial)
            for d, initial in zip(DEPTHS_UM, before, strict=True)
        ]

    s = run.fire(DIAGNOSTIC, 3.0, seed=seed)
    run.wait(0.017)
    early = sample()
    run.wait(0.003)
    delta = sample()
    # A pulse called diagnostic in the experiment need not leave every
    # synthetic phenotype intact. Count by the very same criterion.
    run.wait(0.080)
    epidermis = run.damage()["epidermis"]
    return dict(
        rise_c=delta[0],
        radiometry=[
            dict(depth_um=d, after_pulse_20ms_c=end, from_onset_20ms_c=start)
            for d, end, start in zip(DEPTHS_UM, delta, early, strict=True)
        ],
        seed=seed,
        central_fractions=epidermis.fraction_over_one[MID, MID].ravel().tolist(),
        peak_c=float(epidermis.peak_c.max()),
        tiles_over_half=int(np.sum(epidermis.fraction_over_one >= 0.5)),
        light_error=s.light.fractions()["error"],
        heat_error=run.balance()["relative"],
    )


def response(run, spot, delta, seed):
    run.reset()
    beam = Beam(spot, 1)
    # Generate one 3-D deposition for the unexposed patch and change
    # only its magnitude. Each trial starts before the spray.
    grid = run._optics(run.wavelength_nm)
    unit = grid.shoot(beam, rays=run.rays, seed=seed, sides=run.sides)
    trials = []

    def evaluate(fluence):
        run.reset()
        run._spray(CSC, beam)
        run._resolve()
        run._illuminate(
            replace(
                unit,
                incident_j=unit.incident_j * fluence,
                specular_j=unit.specular_j * fluence,
                quantum_j=unit.quantum_j * fluence,
            ),
            0.003,
        )
        run.wait(0.10)
        epidermis = run.damage()["epidermis"]
        centre = epidermis.fraction_over_one[MID, MID].ravel()
        if centre.size != 4 or not np.all(np.isfinite(centre)):
            raise ValueError("Missing central epidermis")
        trials.append(
            dict(
                fluence=fluence,
                fractions=centre.tolist(),
                dried=float(epidermis.fraction_dried[MID, MID].max()),
                heat_error=run.balance()["relative"],
            )
        )
        return np.median(centre) >= 0.5

    # Keep the instrument's dose limits. No extrapolation of a failed bracket.
    lo, hi = 0.0, 100.0 if spot == 8 else 40.0
    result = dict(
        spot_mm=spot, seed=seed, light_error=unit.fractions()["error"], trials=trials
    )
    if not evaluate(hi):
        return dict(
            **result,
            half_epidermis_j_cm2=None,
            k_star_c=None,
            minimum_k_star_c=delta * hi / DIAGNOSTIC.fluence_j_cm2,
        )
    while hi - lo > 0.05:
        f = (lo + hi) / 2
        if evaluate(f):
            hi = f
        else:
            lo = f
    threshold = (lo + hi) / 2
    return dict(
        **result,
        bracket=[lo, hi],
        half_epidermis_j_cm2=threshold,
        k_star_c=delta * threshold / DIAGNOSTIC.fluence_j_cm2,
    )


def predict(device, pigment, blood, seed, rays):
    print(f"PPTR at {100 * pigment:g}% pigment", file=sys.stderr, flush=True)
    p = Patch(
        (SIZE, SIZE), pitch_mm=0.02, dz_mm=0.01, melanin=pigment, dermal_blood=blood
    )
    run = Laser(p, device=device, rays=rays, wavelength_nm=755, initial_c=BASELINE_C)
    control = diagnostic(run, seed)
    return dict(
        melanin=pigment,
        dermal_blood=blood,
        diagnostic=control,
        treatment=[
            response(run, spot, control["rise_c"], seed + spot) for spot in (8, 12)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    rays = 6 << 20
    results = [
        predict(args.device, m, b, 755, rays)
        for m, b in ((0.02, 0.0094), (0.04, 0.0131), (0.172, 0.0055))
    ]
    encoded = (
        json.dumps(
            dict(
                nm=755,
                rays=rays,
                diagnostic_j_cm2=DIAGNOSTIC.fluence_j_cm2,
                initial_c=BASELINE_C,
                pulse_ms=3,
                cooling_ms=[50, 30],
                cases=results,
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")
