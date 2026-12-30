"""Apply both locked local laws to a single, predeclared comparison.

Inputs are the original JATS XML articles specified in LOCAL-FORCE.md.
No fitting code, ranking of laws, or external data is needed by the engine.
"""

import argparse
from dataclasses import replace
import hashlib
import itertools
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from drillbench.studio.grinding import observations, GrindingLaw, Observation
from drillbench.studio.contact_law import (
    ball_contact,
    frozen,
    reaction,
    EFFECTIVE_EDGES,
    FORCE_SET,
    FROZEN,
)
from drillbench.studio.thermal import AMBIENT, BONE_SHARE, dry_source

PORCINE = "10.1038/s41598-025-01576-0"
ILIAC = "10.3390/medicina57010071"


def original(path, doi, number):
    xml = ElementTree.parse(path)
    if xml.findtext(".//article-id[@pub-id-type='doi']") != doi:
        raise ValueError("Unexpected article")
    (table,) = [
        x for x in xml.iter("table-wrap") if x.findtext("label") == f"Table {number}"
    ]
    return [
        [" ".join("".join(item.itertext()).split()) for item in row]
        for row in table.iter("tr")
    ]


def conditions(pig, human):
    table = original(pig, PORCINE, 2)
    if len(table) != 30 or "Lateral feed force" not in table[0][-1]:
        raise ValueError("Invalid porcine table")
    porcine = []
    for index, row in enumerate(table[1:], 1):
        n, order, rpm, feed, depth, density, fy = map(float, row)
        if not (
            n == index
            and 4000 <= rpm <= 6000
            and 1 <= feed <= 3
            and 0.3 <= depth <= 0.5
            and fy > 0
            and 0.6 <= density <= 0.9
        ):
            raise ValueError("Unexpected lateral-feed conditions")
        porcine.append((rpm, feed, depth, density, fy))
    table = original(human, ILIAC, 1)
    values = {}
    for series, atmosphere in (("1d", "Dry"), ("1w", "Wet")):
        (row,) = [r for r in table if r[0] == series]
        if row[1:4] != ["Cortical", atmosphere, "Manual"]:
            raise ValueError("Unexpected iliac series")
        baseline = [float(s.split("±")[0].replace("−", "-")) for s in row[5:8]]
        values[atmosphere] = math.hypot(*baseline)
    return np.array(porcine), values


def describe(x):
    return dict(min=float(min(x)), median=float(np.median(x)), max=float(max(x)))


def force_summary(errors):
    a = np.asarray(errors)
    return dict(
        mae=np.abs(a).mean(0).tolist(),
        max_abs=np.abs(a).max(0).tolist(),
        rmse=np.sqrt((a * a).mean(0)).tolist(),
    )


def dry_comparison(rows, law):
    samples = []
    for r in rows:
        p = ball_contact(
            2.0, r.depth_mm, r.feed_mm_min / 60, r.rpm, EFFECTIVE_EDGES, order=64
        )
        pred = reaction(p, law)
        src, energy = dry_source(p, law)
        seconds = np.linspace(-3.0, 6.0, 901)
        t = src.rise(seconds, 0.1)
        peak = float(t.max())
        temperatures = {
            str(share): AMBIENT + peak * share / BONE_SHARE
            for share in (0.05, BONE_SHARE, 0.3)
        }
        samples.append(
            dict(
                id=r.id,
                split=r.split,
                ft_n=abs(pred.force_n[1]),
                fn_n=abs(pred.force_n[2]),
                specific_j_mm3=pred.specific_j_mm3,
                rate_mm3_s=pred.rate_mm3_s,
                torque_nm=pred.torque_nm,
                residual_n=(pred.observed_axes - [r.ft_n, r.fn_n]).tolist(),
                energy=energy,
                peak_c=temperatures,
                temperature_error_c=AMBIENT + peak - r.tmax_c,
                integration_change_c=float(
                    abs(peak - src.rise(seconds, 0.1, order=256).max())
                ),
            )
        )
    out = {}
    for group in ("fit", "check", "all"):
        items = [s for s in samples if s["split"] == group or group == "all"]
        out[group] = dict(
            ids=[s["id"] for s in items],
            projected_ft_fn_n=force_summary([s["residual_n"] for s in items]),
            temperature_c=force_summary([s["temperature_error_c"] for s in items]),
            specific_j_mm3=describe([s["specific_j_mm3"] for s in items]),
        )
    return dict(summary=out, samples=samples)


def transfer(pig, human, law=None, base=None):
    def prediction(d, f, n, z, tilt):
        if base is not None:
            m = base.coupon(Observation(0, "comparison", d, f * 60, n, 0.0, 0.0, 0.0))
            return m["ft_n"], math.hypot(m["ft_n"], m["fn_n"])
        force = reaction(
            ball_contact(2.0, d, f, n, z, tilt_deg=tilt, order=96), law
        ).force_n
        return abs(force[1]), math.hypot(*force)

    states = {}
    for tilt in (0,) if base is not None else (0, 90):
        projected = [prediction(d, f, n, 1, tilt)[0] for n, f, d, _, _ in pig]
        ratio = np.array(projected) / pig[:, 4]
        states[str(tilt)] = dict(
            predicted_over_measured=describe(ratio),
            predicted_n=describe(projected),
            mae_n=float(np.abs(projected - pig[:, 4]).mean()),
        )
    iliac = {}
    for tilt in (0,) if base is not None else (60, 30, 0):
        a = [
            prediction(2.0, f / 60, 64000, EFFECTIVE_EDGES, tilt)[1]
            for f in (50, 55, 60)
        ]
        iliac[str(tilt)] = dict(
            predicted_n=a,
            midpoint_over_reported={k: a[1] / b for k, b in human.items()},
        )
    return dict(porcine_feed_axis=states, iliac_resultant=iliac)


def vertical(law):
    rows = []
    for f, n in itertools.product((2, 4, 7), (20000, 40000, 60000)):
        loads = []
        for z in (2, 4, 8):
            patch = ball_contact(1.65, 1.65, f, n, z, plunge=True, order=160)
            a = reaction(patch, law)
            alternative = reaction(patch, replace(law, speed_floor=0.05))
            loads.append(
                dict(
                    edges=z,
                    thrust_n=a.force_n[2],
                    power_w=a.drive_w,
                    torque_nm=a.torque_nm,
                    specific_j_mm3=a.specific_j_mm3,
                    low_floor_thrust_n=alternative.force_n[2],
                )
            )
        rows.append(dict(feed_mm_s=f, rpm=n, rate_mm3_s=a.rate_mm3_s, scenarios=loads))
    return rows


def evaluate(pig, human):
    lock = json.loads(FORCE_SET.read_bytes())
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != lock[
        "inner_fit_sha256"
    ] or lock["retained"] != ["size:bite", "size-slip:speed"]:
        raise ValueError("Unexpected pre-inspection decision")
    rows = observations()
    if {r.id for r in rows if r.split == "check"} != {1, 5, 9}:
        raise ValueError("Unexpected inspection split")
    old = json.loads(FORCE_SET.with_name("grinding-check.json").read_bytes())
    base = GrindingLaw(**old["coefficients"])
    results = {}
    for name in lock["retained"]:
        law = frozen(name)
        results[name] = dict(
            bovine=dry_comparison(rows, law),
            outside=transfer(pig, human, law),
            full_plunge_unlimited=vertical(law),
        )

    def average(field, val):
        return float(np.mean(pig[pig[:, field] == val, 4]))

    return dict(
        preinspection_commit="21e548c",
        force_set_sha256=hashlib.sha256(FORCE_SET.read_bytes()).hexdigest(),
        observations=dict(
            bovine="https://doi.org/10.3390/s20113325",
            porcine="https://doi.org/" + PORCINE,
            porcine_n=len(pig),
            mean_feed_force_ratio_3_to_1=average(1, 3) / average(1, 1),
            iliac="https://doi.org/" + ILIAC,
            iliac_base_vector_norm_n=human,
        ),
        comparison_whole_coupon=transfer(pig, human, base=base),
        retained=results,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--porcine", type=Path, required=True)
    p.add_argument("--iliac", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists")
    pig, human = conditions(args.porcine, args.iliac)
    result = evaluate(pig, human)
    with args.out.open("x", encoding="ascii") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
