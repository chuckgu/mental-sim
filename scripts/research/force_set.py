"""Keep every pre-existing model within one standard error, grouped by row."""

from dataclasses import asdict
import hashlib
import json
import math
import statistics

from drillbench.studio.contact_law import FROZEN
from drillbench.studio.grinding import TRAIN
from .freeze_cut import CANDIDATES, training, fit


def one_se(results):
    if tuple(results) != CANDIDATES:
        raise ValueError("Candidate list is closed")
    summary = {}
    for name, candidate in results.items():
        rows = candidate["folds"]
        if set(rows) != {str(i) for i in TRAIN}:
            raise ValueError("Unexpected cross-validation folds")
        losses = []
        for i, fold in rows.items():
            if sorted(fold["fit_ids"]) != sorted(TRAIN - {int(i)}):
                raise ValueError("Overlapping fit and inner check")
            t, n = fold["log_residual"]
            losses.append(0.5 * (t * t + n * n))
        summary[name] = dict(
            mse=statistics.mean(losses),
            se=statistics.stdev(losses) / math.sqrt(len(losses)),
        )
    reference = min(summary.values(), key=lambda r: r["mse"])
    cutoff = reference["mse"] + reference["se"]
    return dict(
        criterion="retain MSE <= minimum MSE + SE at minimum, n=6 paired rows",
        candidate_count=len(results),
        summary=summary,
        cutoff_mse=cutoff,
        retained=[k for k, v in summary.items() if v["mse"] <= cutoff],
    )


def lock():
    raw = FROZEN.read_bytes()
    original = json.loads(raw)
    result = one_se(original["candidates"])
    rows = training()
    return dict(
        result,
        inner_fit_sha256=hashlib.sha256(raw).hexdigest(),
        train_ids=[r.id for r in rows],
        coefficients={name: asdict(fit(rows, name)) for name in result["retained"]},
    )


if __name__ == "__main__":
    print(json.dumps(lock(), indent=2, allow_nan=False))
