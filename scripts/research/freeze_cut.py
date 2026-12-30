"""Freeze a force model using *only* the six training conditions.

The held-out rows are filtered on identifiers before parsing physical
observations. This module contains no inspection or external data evaluation.
"""

from dataclasses import asdict
from functools import lru_cache
import csv
import json
import math

import numpy as np
from scipy.optimize import least_squares

from drillbench.studio.contact_law import (
    ball_contact,
    reaction,
    LocalLaw,
    EFFECTIVE_EDGES,
)
from drillbench.studio.grinding import Observation, SOURCE, TRAIN, CHECK

CANDIDATES = tuple(
    family + ratio
    for family in ("size:", "size-slip:")
    for ratio in ("constant", "speed", "bite", "speed+bite")
)
ORDER = 28


def training():
    rows = []
    with SOURCE.open(encoding="ascii", newline="") as stream:
        for r in csv.DictReader(stream):
            i = int(r["id"])
            if i in CHECK and r["split"] == "check":
                continue
            if i not in TRAIN or r["split"] != "fit":
                raise ValueError("Invalid training partition")
            rows.append(
                Observation(
                    i,
                    "fit",
                    *map(float, (r[k] for k in list(Observation.__annotations__)[2:])),
                )
            )
    if len(rows) != 6 or {r.id for r in rows} != TRAIN:
        raise ValueError("Expected six distinct training conditions")
    return tuple(sorted(rows, key=lambda r: r.id))


def _guard(rows, full):
    permitted = set(training())
    if (
        len(rows) not in ((6,) if full else (5, 6))
        or not all(row in permitted for row in rows)
        or len(set(rows)) != len(rows)
    ):
        raise ValueError("Local force fit accepts only the fixed training conditions")


@lru_cache(maxsize=12)
def _patch(row, order=ORDER):
    return ball_contact(
        2.0, row.depth_mm, row.feed_mm_min / 60, row.rpm, EFFECTIVE_EDGES, order=order
    )


def _law(x, model):
    if model.startswith("size:"):
        x = [*x[:2], 0.0, *x[2:]]
    return LocalLaw(
        math.exp(x[0]),
        float(x[1]),
        float(x[2]),
        math.exp(x[3]),
        float(x[4]),
        float(x[5]) if "speed" in model else 0.0,
        float(x[-1]) if "bite" in model else 0.0,
    )


def fit(rows, model):
    """Six conditions for the final fit, five per inner fold."""
    _guard(rows, False)
    if model not in CANDIDATES:
        raise ValueError("Invalid force model")
    samples = [_patch(r) for r in rows]
    truth = np.array([(r.ft_n, r.fn_n) for r in rows])

    # Each row represents one entire coupon geometry, not a surface sample.
    def stack(key):
        return np.array([getattr(p, key) for p in samples])

    v = stack("surface_m_s")
    bite = stack("bite_um")
    area = stack("area")
    rate = stack("rate")
    tangent = stack("tangent")[:, :, 1:]
    outward = stack("outward")[:, :, 1:]

    def residual(x):
        u, k, rub = _law(x, model).fields(bite, v)
        ft = u * rate / v + rub * area
        y = np.einsum("ij,ijk->ik", ft, tangent) + np.einsum(
            "ij,ijk->ik", ft * k, outward
        )
        # +Y feed reaction magnitude and +Z support. A negative support
        # cannot explain the coupon even if its absolute value would match.
        return np.log(np.maximum(y * [1.0, -1.0], 1e-10) / truth).ravel()

    extra = int("speed" in model) + int("bite" in model)
    # Numerical/monotonicity priors only. These are not measured limits.
    lower = [-8.0, 0.0, -0.9, -4.0, 0.0] + [-1.0] * extra
    upper = [8.0, 0.95, 1.0, 4.0, 5.0] + [1.0] * extra
    start = [1.0, 0.5, 0.0, 0.7, 0.03] + [0.0] * extra
    if model.startswith("size:"):
        for vector in (lower, upper, start):
            vector.pop(2)
    result = least_squares(
        residual,
        start,
        bounds=(lower, upper),
        max_nfev=500,
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return _law(result.x, model)


def evaluate_fit(test, law):
    prediction = reaction(_patch(test), law)
    p = prediction.observed_axes
    y = np.array([test.ft_n, test.fn_n])
    return dict(
        predicted_n=p.tolist(),
        residual_n=(p - y).tolist(),
        log_residual=np.log(p / y).tolist(),
    )


def select(rows):
    rows = tuple(rows)
    _guard(rows, True)
    models = {}
    for candidate in CANDIDATES:
        folds = {}
        for row in rows:
            train = tuple(t for t in rows if t.id != row.id)
            law = fit(train, candidate)
            folds[str(row.id)] = dict(
                fit_ids=[r.id for r in train],
                coefficients=asdict(law),
                **evaluate_fit(row, law),
            )
        e = np.array([f["log_residual"] for f in folds.values()])
        models[candidate] = dict(log_rmse=float(np.sqrt(np.mean(e * e))), folds=folds)
    selected = min(models, key=lambda k: models[k]["log_rmse"])
    law = fit(rows, selected)
    refined = max(
        float(
            abs(
                reaction(_patch(row, 96), law).observed_axes
                - reaction(_patch(row), law).observed_axes
            ).max()
        )
        for row in rows
    )
    return dict(
        source="https://doi.org/10.3390/s20113325",
        table=2,
        train_ids=[r.id for r in rows],
        effective_edges=EFFECTIVE_EDGES,
        quadrature_order=ORDER,
        criterion="LOO pooled log RMSE of projected forces",
        candidates=models,
        selected=selected,
        coefficients=asdict(law),
        max_training_quadrature_change_n=refined,
        fitting={str(r.id): evaluate_fit(r, law) for r in rows},
    )


if __name__ == "__main__":
    print(json.dumps(select(training()), indent=2, allow_nan=False))
