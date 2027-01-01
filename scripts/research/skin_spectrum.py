"""Check the fixed colour calibration against ISSA v4 cheek SCI aggregates.

Download the XLSX independently from doi:10.6084/m9.figshare.28228571.v4.
The three group parameter sets were estimated on this same dataset.
No subject records, measured spectra or images are written. The grouping
variable L* also depends on reflectance. There is no melanin ground truth.
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from drillbench.skin import Patch, Beam, Layer, Laser, Vessel
from drillbench.skin.materials import pigment_cm
from drillbench.skin.photons import Transport
from drillbench.skin.reflectance import KNOTS, Reflectance


def _rows(archive, sheet):
    strings = [
        "".join(s.itertext())
        for s in ET.fromstring(archive.read("xl/sharedStrings.xml"))
    ]
    with archive.open(f"xl/worksheets/sheet{sheet}.xml") as f:
        for _, row in ET.iterparse(f):
            if row.tag.endswith("}row"):
                result = {}
                for c in row:
                    v = c.findtext("{*}v")
                    col = "".join(k for k in c.attrib["r"] if k.isalpha())
                    result[col] = strings[int(v)] if c.get("t") == "s" else v
                yield result
                row.clear()


def cheeks(source):
    groups = [[], [], []]
    with zipfile.ZipFile(source) as data:
        if not any(
            row.get("P") == "2" and row.get("Q") == "Cheek" for row in _rows(data, 1)
        ):
            raise ValueError("Check the ISSA cheek code")
        for i, r in enumerate(_rows(data, 2)):
            if i == 11:
                if r["BK"] != "L*" or r["G"] != "G" or r["I"] != "I":
                    raise ValueError("Unexpected ISSA columns")
                cols = [
                    k
                    for k, v in r.items()
                    if v and v.isdigit() and 450 <= int(v) <= 700
                ]
                nm = np.array([float(r[k]) for k in cols])
                if not np.array_equal(nm, np.arange(450, 701, 10)):
                    raise ValueError("Expected 10 nm intervals")
            if i < 12 or r.get("G") != "2" or r.get("I") != "SCI":
                continue
            lightness = float(r["BK"])
            values = np.array([float(r[k]) for k in cols]) / 100.0
            groups[int(lightness < 60) + int(lightness < 45)].append(
                np.r_[lightness, np.interp(KNOTS, nm, values)]
            )
    return groups


# Rounded estimates supplied by the independent ISSA colour fit.
# Keep whole-blood absorption, use identical inputs for all checks.
RECIPES = {
    3.33: (0.71, ((0.0213, 0.0101), (0.0424, 0.0138), (0.1627, 0.0109))),
    4.0: (0.47, ((0.020, 0.0094), (0.040, 0.0131), (0.172, 0.0055))),
}


def stack(epidermis=0.07, depth=8.0):
    return (
        Layer("epidermis", epidermis),
        Layer("dermis", 1.2),
        Layer("fat", depth - 1.2 - epidermis),
    )


def plane(patch, nm, device, rays, seed):
    grid = Transport(
        patch.labels,
        patch.xy,
        [t.at(nm) for t in patch.tags],
        index=patch.index,
        plane=True,
        device=device,
    )
    q = grid.shoot(Beam(1, 1), rays=rays, seed=seed)
    return q.fractions()


def lightness(reflectance):
    # D65-relative sRGB luminance from linear values, including specular.
    image = Reflectance(
        KNOTS, (1.0, 1.0), np.asarray(reflectance)[:, None, None], 0.0, ()
    )
    y = float(image.linear[0, 0] @ np.array([0.2126729, 0.7151522, 0.0721750]))
    return (
        116 * y ** (1.0 / 3.0) - 16 if y > (6.0 / 29.0) ** 3 else y * (29.0 / 3.0) ** 3
    )


def lab(diffuse):
    """CIELAB from area-mean band reflectance. No sRGB clipping or transfer curve."""
    r = Reflectance(KNOTS, (1.0, 1.0), np.asarray(diffuse)[:, None, None], 0.0, ())
    rgb_xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = (rgb_xyz @ r.linear[0, 0]) / rgb_xyz.sum(axis=1)
    e = 6.0 / 29.0
    x, y, z = np.where(xyz > e**3, np.cbrt(xyz), xyz / (3 * e**2) + 4.0 / 29)
    return np.array([116 * y - 16, 500 * (x - y), 200 * (y - z)])


def colour(device, rays=4 << 20, repeats=4, *, vessel_so2=0.85):
    vessel = Vessel(((0.0, -1.5, 0.30), (0.0, 1.5, 0.30)), 0.25)
    patch = Patch(
        (3.0, 3.0),
        pitch_mm=0.025,
        dz_mm=0.01,
        vessels=(vessel,),
        vessel_so2=vessel_so2,
    )
    run = Laser(patch, device=device)
    rows = []
    for j in range(repeats):
        seed = 2871 + 20 * j
        r = run.picture(KNOTS, seed=seed, rays=rays, paired=False)
        ny, nx = r.diffuse.shape[1:]
        x = abs((np.arange(nx) + 0.5 - nx / 2) * r.pixel_mm[0])
        y = abs((np.arange(ny) + 0.5 - ny / 2) * r.pixel_mm[1])

        def read(mask):
            return r.diffuse[:, mask[None, :] & (y[:, None] < 1.0)].mean(axis=1)

        centre = read(x < 0.1)
        side = read((x >= 0.45) & (x < 0.75))
        rows.append(
            dict(
                seed=seed,
                centre=centre.tolist(),
                flank=side.tolist(),
                delta_lab=(lab(centre) - lab(side)).tolist(),
                error=max(e["error"] for e in r.energy),
            )
        )
    a, b = [lab(np.mean([r[k] for r in rows], axis=0)) for k in ("centre", "flank")]
    return dict(
        depth_mm=0.30,
        vessel_so2=vessel_so2,
        diameter_mm=0.25,
        centre_lab=a.tolist(),
        flank_lab=b.tolist(),
        delta_lab=(a - b).tolist(),
        rays_per_band=rays,
        independent=rows,
    )


def arm(device, rays):
    rows = []
    for label, mu, observed in (
        ("covered", 360.0, (0.36, 0.55)),
        ("exposed", 770.0, (0.26, 0.48)),
    ):
        # Keep the absorption derived at 694 nm and the authors' 100 um layer.
        patch = Patch(
            (0.01, 0.01),
            layers=stack(0.1),
            basal_ratio=1.0,
            melanin=mu / 100 / pigment_cm(694),
            dermal_blood=0.006,
        )
        runs = [
            plane(patch, nm, device, rays, 8619 + i) for i, nm in enumerate((585, 694))
        ]
        rows.append(
            dict(
                group=label,
                coefficient_m=mu,
                observed=observed,
                predicted=[t["total_reflection"] for t in runs],
                maximum_residual=max(t["error"] for t in runs),
            )
        )
    return rows


def compatible(observations, exponent, device, rays):
    so2, options = RECIPES[exponent]
    results = []
    for name, (pigment, b), records in zip(
        ("L>=60", "45<=L<60", "L<45"), options, observations, strict=True
    ):
        rows = np.array(records)
        if not rows.size:
            raise ValueError("L* group is empty")
        patch = Patch(
            (0.01, 0.01),
            layers=stack(),
            melanin=pigment,
            dermal_blood=b,
            dermal_so2=so2,
            melanin_exponent=exponent,
        )
        runs = [
            plane(patch, wave, device, rays, 1931 + i) for i, wave in enumerate(KNOTS)
        ]
        sim = np.array([r["total_reflection"] for r in runs])
        error = sim - rows[:, 1:].mean(axis=0)
        sd = rows[:, 1:].std(axis=0, ddof=1)
        results.append(
            dict(
                group=name,
                melanosomes=pigment,
                dermal_blood=b,
                dermal_so2=so2,
                spectra=len(rows),
                L_star=float(rows[:, 0].mean()),
                predicted_L_star=lightness(sim),
                rms=float(np.mean(error**2) ** 0.5),
                within_group_sd_range=[float(sd.min()), float(sd.max())],
                mean_abs_error=float(abs(error).mean()),
                mean_bias=float(error.mean()),
                largest_error_nm=KNOTS[int(np.argmax(abs(error)))],
                max_abs_error=float(abs(error).max()),
                predicted=sim.tolist(),
                max_se=max(r["diffuse_se"] for r in runs),
                maximum_residual=max(r["error"] for r in runs),
            )
        )
    return results


def compare(xlsx, device):
    groups = cheeks(xlsx)
    rays = 1 << 20
    return dict(
        study="ISSA v4",
        mode="cheek SCI (calibration)",
        wavelengths_nm=KNOTS,
        first_seed=1931,
        rays=rays,
        depth_mm=8.0,
        selected_exponent=4.0,
        groups=compatible(groups, 4.0, device, rays),
        alternative_3_33=compatible(groups, 3.33, device, rays),
        forearm=arm(device, rays),
        vessel=colour(device),
        sensitivity=[colour(device, vessel_so2=s) for s in (0.47, 0.75, 1.0)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("xlsx", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = json.dumps(compare(a.xlsx, a.device), indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(result + "\n")
    else:
        print(result)
