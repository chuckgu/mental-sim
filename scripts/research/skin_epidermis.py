"""Human-skin comparisons with fixed inputs and distinct measurement endpoints.

The central column of a top hat in a laterally uniform stack is the
integral of a pencil beam's absorbed profile inside that disk. The
peripheral escape boundary here lies well outside the irradiated disk.
No lateral thermal flux in the central column. Compare the proxy without
equating it to a visible sign or to the histological endpoint.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from drillbench.skin import Beam, Patch
from drillbench.skin.heat import AIR, POOL, SPRAY, Heat, Mesh
from drillbench.skin.materials import BULK, SKIN, pigment_cm
from drillbench.skin.photons import Transport
from drillbench.studio.bioheat import disk
from .skin_response import record, Response, Source

HX = 0.10
HZ = 0.005


def pencil(wave, epidermis, pigment, ratio, device):
    n = 128
    p = Patch(
        (HZ, HZ),
        pitch_mm=HZ,
        epidermis_mm=epidermis,
        melanin=pigment,
        basal_ratio=ratio,
    )
    optical = [t.at(wave) for t in p.tags]
    m = Transport(
        np.broadcast_to(p.labels, (len(p.z), n, n)),
        (HX, HX, HZ),
        optical,
        index=p.index,
        device=device,
    )
    light = m.shoot(Beam(0.000001, 1.0), rays=2 << 20, seed=265)
    dose = light.dose_j / light.incident_j
    thermal = Mesh.from_patch(p, 1, np.ones(len(p.z), int))
    cells = np.arange(round(epidermis / HZ))
    return dose, thermal, cells, light.fractions()


def central(dose, diameter):
    axis = (np.arange(dose.shape[1]) + 0.5 - dose.shape[1] / 2) * HX
    f = disk(axis, axis, HX, diameter / 2)
    return np.einsum("zij,ij->z", dose, f)


def probe(mesh, cells, profile, ms, spurt, delay):
    # 10 J/cm² is only a basis vector. Heat is linear, Omega isn't.
    unit = 10.0
    seconds = ms * 0.001

    def trace(fluence):
        heat = Heat(mesh, device="cpu")
        end = 0.05
        bath = AIR
        if spurt:
            heat.advance(0.001 * spurt, bath=SPRAY)
            heat.advance(0.001 * delay, bath=POOL)
            bath = POOL
        before = float(heat.temperatures().min())
        power = (
            Source(profile[:, None, None] * (HZ / 10) ** 2 * fluence, "cpu")
            if fluence
            else None
        )
        a, dt1 = record(heat, seconds, bath, cells, power)
        b, dt2 = record(heat, end, bath, cells)
        return np.vstack((a, b)).astype(float), np.r_[dt1, dt2], before, heat.balance()

    t0, dt0, low, _ = trace(0.0)
    t1, dt1, _, balance = trace(unit)
    if not np.array_equal(dt0, dt1):
        raise ValueError("Incompatible time grids")
    response = Response(t0, (t1 - t0) / unit, dt0, SKIN)
    x = response.threshold()
    return dict(
        pulse_ms=ms,
        spray_ms=spurt,
        delay_ms=delay if spurt else 0,
        before_c=low,
        minimum_unheated_c=float(t0.min()),
        omega_one_j_cm2=x,
        half_thickness_j_cm2=response.threshold(0.5),
        bulk_first_j_cm2=Response(t0, (t1 - t0) / unit, dt0, BULK).threshold(),
        peak_at_threshold_c=response.maximum(x),
        phase_limit=(low <= 0 or response.maximum(x) >= 100),
        unit_balance=balance["relative"],
    )


def ruby(device):
    out = []
    for group, mu in (("covered", 360.0), ("exposed", 770.0)):
        for thickness in (0.10, 0.07):
            # Melanin-only optical depth fixed to the published 100 um
            # equivalent; independent of the apparent cross-section.
            volume = mu / 100.0 * (0.1 / thickness) / pigment_cm(694)
            for ratio in (1.0, 3.0):
                dose, mesh, cells, book = pencil(694, thickness, volume, ratio, device)
                for diameter in (2, 5):
                    profile = central(dose, diameter)
                    row = probe(mesh, cells, profile, 0.5, 0, 0)
                    out.append(
                        dict(
                            group=group,
                            coefficient_m=mu,
                            epidermis_mm=thickness,
                            basal_ratio=ratio,
                            fraction=volume,
                            beam_mm=diameter,
                            energy_error=book["error"],
                            **row,
                        )
                    )
    return out


def dye(device):
    out = []
    for nm in (585, 595):
        for fraction in (0.035, 0.135, 0.25):
            dose, mesh, cells, book = pencil(nm, 0.07, fraction, 3.0, device)
            profile = central(dose, 5.0)
            times = (1.5,) if nm == 585 else (1.5, 10.0, 40.0)
            spray = (0, 50, 100, 200, 300) if nm == 585 else (0, 100)
            for duration in times:
                for ms in spray:
                    out.append(
                        dict(
                            wavelength_nm=nm,
                            melanosomes=fraction,
                            energy_error=book["error"],
                            **probe(mesh, cells, profile, duration, ms, 10.0),
                        )
                    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = json.dumps(
        dict(
            rays=2**21,
            seed=265,
            height_mm=HZ,
            norvang=ruby(a.device),
            dye_laser=dye(a.device),
        ),
        indent=2,
        allow_nan=False,
    )
    if a.output:
        a.output.write_text(result + "\n")
    else:
        print(result)
