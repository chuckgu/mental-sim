"""Optical checks. External programs are never fetched or bundled here.

Run --prepare in a new directory outside the repository, compile MCML 1.2
and mcxyz July 2019 separately, then run them there as
    ./mcml-run layers.mci
    ./mcxyz curve > curve.log
Run --compare against that directory. All optical coefficients in cm^-1.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from drillbench.skin.photons import Beam, Optical, Transport, slab


# One synthetic 1.6 mm piece, 10 um cells. Last 10 um of the epidermis
# contain 25% melanosomes (Tunnell 2003). Fat is a common test input.
H = 0.01
N = 160
INDEX = 1.37
MATERIALS = (
    Optical(2.4, 470, 0.79),
    Optical(89.3, 470, 0.79),
    Optical(2.4, 129, 0.79),
    Optical(1.0, 100, 0.9),
    Optical(191, 467, 0.99),
)
LAYERS = (6, 1, 120, 33)


def volume(vessel):
    z = np.repeat(np.arange(len(LAYERS), dtype=np.uint8), LAYERS)
    if not vessel:
        return z[:, None, None]
    grid = np.broadcast_to(z[:, None, None], (N, N, N)).copy()
    u = (np.arange(N) + 0.5) * H
    z, y, x = np.ogrid[:N, :N, :N]
    mid = N * H / 2 + 0.22 * np.sin(2 * np.pi * u[y] / (N * H))
    grid[(u[x] - mid) ** 2 + (u[z] - 0.30) ** 2 < 0.05**2] = 4
    return grid


def prepare(folder):
    """Only write input files, never modify either reference program."""
    if folder.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("use a fresh directory outside this repository")
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("external reference inputs require an empty directory")
    h = H / 10
    mci = [
        "1.0",
        "1",
        "layers.mco A",
        "2000000",
        f"{h} 0.01",
        f"{N} 1 1",
        str(len(LAYERS)),
        "1",
    ]
    for count, m in zip(LAYERS, MATERIALS):
        mci.append(f"{INDEX} {m.absorption_cm} {m.scattering_cm} {m.g} {h * count}")
    (folder / "layers.mci").write_text("\n".join(mci + [str(INDEX), ""]))
    # mcxyz casts negative sub-voxel coordinates to 0. Put the exterior
    # beyond a transparent guard so these coordinates are not absorbing tissue.
    cube = np.pad(1 + volume(True), 1, constant_values=len(MATERIALS) + 1)
    v = [
        2.0,
        *cube.shape,
        h,
        h,
        h,
        0,
        0,
        1,
        0,
        0,
        h + 1e-10,
        0,
        0,
        1e12,
        0,
        0,
        1,
        0.05,
        0,
        len(MATERIALS) + 1,
    ]
    for m in MATERIALS:
        v.extend((m.absorption_cm, m.scattering_cm, m.g))
    v.extend((1e-5, 1e-5, 0.5))
    (folder / "curve_H.mci").write_text("".join(f"{k}\n" for k in v))
    cube.transpose(0, 2, 1).tofile(folder / "curve_T.bin")


def benchmarks(device):
    thin = slab(Optical(10, 90, 0.75), 0.2, device=device)
    thick = slab(Optical(10, 90, 0), None, index=1.5, device=device)
    out = {}
    for name, obs, key, ref in [
        ("van_de_hulst_R", thin, "diffuse", 0.09739),
        ("van_de_hulst_T", thin, "transmitted", 0.66096),
        ("giovanelli_total", thick, "diffuse", 0.2600),
    ]:
        r = obs[key] + (obs["specular"] if key == "diffuse" else 0.0)
        out[name] = dict(
            reference=ref,
            estimate=r,
            se=obs[key + "_se"],
            z=(r - ref) / obs[key + "_se"],
        )
    return dict(
        rays=2**20, seed=96, batches=32, thin=thin, semi_infinite=thick, checks=out
    )


def profile(folder, vessel, device):
    labels = volume(vessel)
    h = H / 10
    if vessel:
        raw = np.fromfile(folder / "curve_F.bin", dtype=np.float32)
        fluence = raw.reshape((N + 2,) * 3).transpose(0, 2, 1)[1:-1, 1:-1, 1:-1]
        coeff = np.array([m.absorption_cm for m in MATERIALS])
        ref = fluence * coeff[labels] * h**3
        count = int(
            re.search(r"Nphotons = (\d+)", (folder / "curve.log").read_text())[1]
        )
    else:
        text = (folder / "layers.mco").read_text().split("\nA_z ")[1].split("\n", 1)[1]
        ref = np.array(text.split()[:N], float).reshape(N, 1, 1) * h
        count = 2_000_000
    sim = Transport(
        labels,
        H,
        MATERIALS,
        index=1.0 if vessel else INDEX,
        plane=not vessel,
        device=device,
    )
    light = sim.shoot(Beam(1, 1), rays=2**22, seed=97)
    dose = light.dose_j / light.incident_j

    def depth(d):
        return d.reshape(N // 10, -1).sum(axis=1)

    def components(d):
        return np.bincount(labels.ravel(), weights=d.ravel())

    return dict(
        external_rays=count,
        rays=light.rays,
        seed=97,
        step_mm=10 * H,
        external_bins=depth(ref).tolist(),
        bins=depth(dose).tolist(),
        external_tissue=components(ref).tolist(),
        tissue=components(dose).tolist(),
        relative_l1=float(np.abs(depth(dose) - depth(ref)).sum() / ref.sum()),
        balance=light.fractions(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--prepare", type=Path)
    g.add_argument("--compare", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.prepare:
        prepare(args.prepare)
        return
    data = benchmarks(args.device)
    if args.compare:
        for vessel, name in ((False, "mcml"), (True, "mcxyz")):
            data[name] = profile(args.compare, vessel, args.device)
    s = json.dumps(data, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(s + "\n")
    else:
        print(s)


if __name__ == "__main__":
    main()
