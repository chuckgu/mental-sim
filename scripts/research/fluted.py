"""Reproduce the frozen analysis from local originals, without printing tables.

With --spaced the same steps give the second version, MILLING-2.md.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.optimize import brentq

from drillbench.studio.contact_law import ball_contact, reaction
from drillbench.studio.fluted import (
    FlutedLaw,
    FLUTED,
    SPACED,
    AREA,
    RATIOS,
    EDGES,
    BOUND_UM,
    MAX_BITE_UM,
    spaced,
)
from drillbench.studio.material import Composition
from .inspect_cut import original, PORCINE

PDF_SHA = "ddbc3eda8d80420e10609474d6a43bea64966d8eb3944267b44a2f00a305c9b9"
SEED = 17081
GRID = np.arange(1001) / 1000.0


def dillon(path):
    pdf = Path(path)
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA:
        raise ValueError("Use the original article specified in FLUTED-PROTOCOL.md")
    page = subprocess.run(
        ["pdftotext", "-layout", "-", "-"],
        input=pdf.read_bytes(),
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.decode("utf8")
    before = page.split("TABLE A1. Force magnitude data", 1)[-1]
    angle, rows = before.split("TABLE A2. Mean force", 1)
    cap = rows.split("TABLE A3.", 1)[0]
    results = [
        list(map(float, line.split()))
        for line in cap.splitlines()
        if re.fullmatch(r"(?:\s*\d+\.\d+){4}\s*", line)
    ]
    g = np.array(results)
    if (
        g.shape != (14, 4)
        or len(np.unique(g[:, :2], axis=0)) != 14
        or len(np.unique(g[:, 0])) != 4
        or not np.all(g > 0.0)
        or "80,000 RPM" not in cap
    ):
        raise ValueError("Unexpected axial or lateral data")
    # Only the four means appear in this line. The values in parentheses
    # are sample dispersions, never additional force conditions.
    head = angle.split("Mean (standard deviation)")[-1].splitlines()[0]
    averages = np.array([float(x) for x in re.findall(r"\s(\d+\.\d+)\s*\(", head)])
    if len(averages) != 4:
        raise ValueError("Unexpected angle controls")
    return g, averages


def pig_conditions(path):
    table = original(path, PORCINE, 2)
    if len(table) != 30 or "Lateral feed force" not in table[0][-1]:
        raise ValueError("Expected lateral-force measurements")
    result = []
    for i, row in enumerate(table[1:], 1):
        j, _, rpm, f, d, _, fy = map(float, row)
        if not (
            j == i
            and 4000 <= rpm <= 6000
            and 1 <= f <= 3
            and 0.3 <= d <= 0.5
            and fy > 0
        ):
            raise ValueError("Unexpected external condition")
        result.append((rpm, f, d, fy))
    return np.array(result)


def patch(d, f, z, r=2.5, angle=20, law=FLUTED):
    return ball_contact(
        r,
        d,
        f,
        80000,
        z,
        tilt_deg=angle,
        spin=-1,
        order=48,
        passing=spaced if law == SPACED else None,
    )


def section(r, d):
    return r * r * math.acos((r - d) / r) - (r - d) * math.sqrt(d * (2 * r - d))


def paired_geometry(i, rate):
    f = (2.0, 4.0)[i]
    radii = (1.5, 2.5)
    return dict(
        depth=[(r, 1.0, rate / section(r, 1.0)) for r in radii],
        feed=[
            (r, brentq(lambda a: section(r, a) - rate / f, 0.0, r), f) for r in radii
        ],
    )


def grouping(labels):
    return [
        (np.flatnonzero(labels != group), np.flatnonzero(labels == group))
        for group in np.unique(labels)
    ]


@dataclass
class Family:
    name: str
    k: float
    log_resultant: np.ndarray

    def estimate(self, y, ix):
        deviation = np.log(y[ix]) - self.log_resultant[:, ix]
        means = deviation.mean(1)
        shape = int(np.argmin(np.mean((deviation - means[:, None]) ** 2, axis=1)))
        factor = math.exp(means[shape])
        a = float(GRID[shape])
        if self.name != AREA:
            law = FlutedLaw(factor, a, self.k)
        else:
            law = FlutedLaw(factor * (1.0 - a), 0.0, self.k, factor * a)
        return law, np.exp(self.log_resultant[shape, :]) * factor

    def bootstrap(self, y, resamples):
        # Sufficient statistics for resampled least-squares residuals.
        err = np.log(y) - self.log_resultant
        counts = np.vstack(
            [np.bincount(row, minlength=len(y)) for row in resamples]
        ).T / len(y)
        scores = err**2 @ counts - (err @ counts) ** 2
        estimates = GRID[scores.argmin(0)]
        return np.quantile(estimates, [0.05, 0.95]).tolist()


def design(patches, law=FLUTED):
    # Coefficient-independent geometry for the predeclared two-column design.
    # Preserve both vector components before taking a norm.
    size = []
    area = []
    for p in patches:
        unit = p.rate / p.surface_m_s
        basis = np.column_stack([p.tangent, p.outward])
        h = np.clip(p.bite_um, BOUND_UM, MAX_BITE_UM) / 0.25
        matrix = np.exp(-GRID[:, None] * np.log(h)[None, :])
        terms = matrix @ (unit[:, None] * basis)
        size.append(terms)
        area.append((1.0 - GRID[:, None]) * terms[0] + GRID[:, None] * (p.area @ basis))
    if law == SPACED:
        return {SPACED: np.stack(size, axis=1)}
    return {FLUTED: np.stack(size, axis=1), AREA: np.stack(area, axis=1)}


def forms(patches, k):
    tensors = design(patches) if not isinstance(patches, dict) else patches
    return {
        key: Family(
            key, k, np.log(np.linalg.norm(a[:, :, :3] + k * a[:, :, 3:], axis=2))
        )
        for key, a in tensors.items()
    }


def score(y, predicted):
    return dict(
        mape_pct=float(100.0 * np.abs(predicted / y - 1.0).mean()),
        log_rmse=float(np.sqrt(np.mean(np.log(predicted / y) ** 2))),
        mae_n=float(np.abs(predicted - y).mean()),
    )


def validate(family, y, depth):
    def check(labels):
        prediction = np.empty(len(y))
        folds = grouping(labels)
        for ix, excluded in folds:
            _, f = family.estimate(y, ix)
            prediction[excluded] = f[excluded]
        return dict(folds=len(folds), **score(y, prediction))

    law, predicted = family.estimate(y, np.arange(len(y)))
    return dict(
        coefficients=asdict(law),
        fit=score(y, predicted),
        omit_condition=check(np.arange(len(y))),
        omit_depth=check(depth),
    )


def extent(values):
    return [float(np.min(values)), float(np.max(values))]


def checks(law, edges, angles, name=FLUTED):
    def resultant(d, f, r=2.5, a=20):
        return math.hypot(*reaction(patch(d, f, edges, r, a, name), law).force_n)

    angular = np.array([resultant(1.0, 2.0, a=tilt) for tilt in (20, 40, 60, 90)])
    differences = {}
    for i, q in enumerate((4.1, 8.4)):
        for key, pairs in paired_geometry(i, q).items():
            a, b = (resultant(d, f, r) for r, d, f in pairs)
            differences.setdefault(key, []).append(a - b)
    return dict(
        angles=score(angles, angular), predicted_small_minus_large_n=differences
    )


def pig_compare(pig, law):
    output = {}
    for tilt in (0, 90):
        patches = [
            ball_contact(2.0, d, f, n, 1, tilt_deg=tilt, order=48) for n, f, d, _ in pig
        ]
        # Same projected axis as the previous external comparison. Holding
        # this sign fixed avoids choosing rotation from the measurements.
        result = [reaction(p, law) for p in patches]
        predicted = np.abs([r.force_n[1] for r in result])
        ratio = predicted / pig[:, -1]
        output[str(tilt)] = dict(
            median_predicted_over_measured=float(np.median(ratio)),
            range_predicted_over_measured=extent(ratio),
            mae_n=float(np.abs(predicted - pig[:, -1]).mean()),
            effective_u_j_mm3=extent([r.specific_j_mm3 for r in result]),
        )
    return output


def report(pdf, xml, version=FLUTED):
    rows, angles = dillon(pdf)
    depths, feed, y, _ = rows.T
    samples = np.random.default_rng(SEED).integers(0, len(y), size=(1000, len(y)))
    fitted = []
    for z in EDGES:
        caps = [patch(d, f, z, law=version) for d, f in zip(depths, feed)]
        volume = sum(float(p.rate.sum()) for p in caps)
        excess = sum(float(p.rate[p.bite_um > MAX_BITE_UM].sum()) for p in caps)
        basis = design(caps, version)
        for k in RATIOS:
            families = forms(basis, k)
            fits = {}
            for name, family in families.items():
                out = validate(family, y, depths)
                law = FlutedLaw(**out["coefficients"])
                if name == version:
                    out["bootstrap_m_90"] = family.bootstrap(y, samples)
                    out["boundary_u_j_mm3"] = float(law.fields(0.5, 1.0)[0])
                    results = [reaction(p, law) for p in caps]
                    out["drive_power_w"] = extent([r.drive_w for r in results])
                    out["torque_n_mm"] = extent([r.torque_nm * 1000.0 for r in results])
                fits[name] = out
            fitted.append(
                dict(
                    edges=z,
                    k=k,
                    forms=fits,
                    upper_extrapolated_fraction=excess / volume,
                )
            )

    # Every fit and bootstrap is complete before these additional contrasts.
    controls = pig_conditions(xml)
    external = []
    for item in fitted:
        z, k = item["edges"], item["k"]
        for name, result in item["forms"].items():
            law = FlutedLaw(**result["coefficients"])
            result["contrasts"] = checks(law, z, angles, name)
            if name == version and z == 8:
                external.append(dict(k=k, by_tilt=pig_compare(controls, law)))
    return dict(
        protocol="fluted-cross-validation/" + version[-1],
        source_sha256=PDF_SHA,
        training_conditions=len(rows),
        held_depths=len(np.unique(depths)),
        spin=-1,
        order=48,
        bootstrap_seed=SEED,
        resamples=len(samples),
        assumptions=fitted,
        external_porcine=dict(n=len(controls), extrapolated=True, results=external),
        trabecular_over_cortex=float(Composition().work_scale[0]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path, help="Dillon 2013 original PDF")
    cli.add_argument("xml", type=Path, help="Porcine JATS file for external comparison")
    cli.add_argument("--spaced", action="store_true", help="Second version")
    a = cli.parse_args()
    out = report(a.pdf, a.xml, SPACED if a.spaced else FLUTED)
    print(json.dumps(out, allow_nan=False, indent=2))
