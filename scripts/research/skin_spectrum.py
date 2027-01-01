"""Compare total simulated reflection to ISSA v4 cheek SCI aggregates.

Download the XLSX independently from doi:10.6084/m9.figshare.28228571.v4.
No subject records, measured spectra or images are written. The grouping
variable L* also depends on reflectance. There is no melanin ground truth.
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from drillbench.skin import Patch, Beam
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


def plane(pigment, nm, device, rays, seed):
    patch = Patch((0.01, 0.01), melanin=pigment)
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


def compare(xlsx, device):
    observations = cheeks(xlsx)
    results = []
    rays = 1 << 20
    for name, pigment, records in zip(
        ("L>=60", "45<=L<60", "L<45"), (0.035, 0.135, 0.25), observations
    ):
        rows = np.array(records)
        if rows.size == 0:
            raise ValueError("L* group is empty")
        runs = [
            plane(pigment, wave, device, rays, 1931 + i) for i, wave in enumerate(KNOTS)
        ]
        sim = np.array([r["total_reflection"] for r in runs])
        error = sim - rows[:, 1:].mean(axis=0)
        results.append(
            dict(
                group=name,
                melanosomes=pigment,
                spectra=len(rows),
                L_star=float(rows[:, 0].mean()),
                predicted_L_star=lightness(sim),
                mean_abs_error=float(abs(error).mean()),
                mean_bias=float(error.mean()),
                largest_error_nm=KNOTS[int(np.argmax(abs(error)))],
                max_abs_error=float(abs(error).max()),
                predicted=sim.tolist(),
                max_se=max(r["diffuse_se"] for r in runs),
            )
        )
    return dict(
        study="ISSA v4",
        mode="cheek SCI",
        wavelengths_nm=KNOTS,
        first_seed=1931,
        rays=rays,
        groups=results,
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
