"""Fit a bounded set of synthetic material factors against aligned observations.

No inverse dynamics or policy fitting. All candidates replay the same actions.
Independent acquisitions must be assigned to the validation split before fitting.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from hashlib import sha256
import io
from itertools import product
import math
from pathlib import Path
import re
import shutil
from tempfile import mkdtemp

import numpy as np

from ..navigation import CASES
from .cases import is_local
from .core import Runtime, evidence
from .exchange import data, table
from .fixtures import digest
from .rig import Rig, PROGRAMS, LIMITS, ENGINE
from .sdk import read_tape, write_tape

FORMAT = "drillbench.material-fit/1"
COLUMNS = (
    "source",
    "split",
    "series",
    "case",
    "policy",
    "lag_ms",
    "step",
    "channel",
    "value",
    "sigma",
)
CHANNELS = {
    "force_n": "force",
    "cut_mm3": "cut",
    "ligament_n": "ligament_load",
    "flow_au_s": "leak",
    "tracking_mm": "error",
    "nerve_mm": "nerve",
}
SPLITS = ("fit", "validation")
GRID = tuple(product((0.6, 0.8, 1.0, 1.2, 1.4, 1.6), (0.65, 0.8, 1.0, 1.2, 1.35)))


def parse(text):
    if not isinstance(text, str) or len(text) > 4 * 1024**2:
        raise ValueError("Expected a measurement CSV up to 4 MiB")
    rows = []
    series = {}
    case_split = {}
    keys = set()
    try:
        records = csv.reader(io.StringIO(text.removeprefix("\ufeff")), strict=True)
        if next(records, None) != list(COLUMNS):
            raise ValueError("Expected columns " + ",".join(COLUMNS))
        for n, values in enumerate(records, 2):
            if len(values) != len(COLUMNS):
                raise ValueError(f"Wrong field count at line {n}")
            r = dict(zip(COLUMNS, values, strict=True))
            code, name, split, channel = (
                r[k] for k in ("case", "series", "split", "channel")
            )
            if not (
                r["source"] in ("synthetic", "phantom")
                and split in SPLITS
                and (code in CASES or is_local(code))
                and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name)
                and (r["policy"] in PROGRAMS or r["policy"] == "recorded")
                and r["lag_ms"] in ("0", "100")
                and channel in CHANNELS
            ):
                raise ValueError(f"Invalid measurement metadata at line {n}")
            r["value"], r["sigma"] = float(r["value"]), float(r["sigma"])
            r["lag_ms"] = int(r["lag_ms"])
            r["step"] = int(r["step"])
            if not (
                0 <= r["step"] <= 105
                and 0 <= r["value"] <= 1e9
                and 1e-9 <= r["sigma"] <= 1e9
            ):
                raise ValueError(f"Invalid step, value or sigma at line {n}")
            key = (name, r["step"], channel)
            if key in keys:
                raise ValueError(f"Repeated sample at line {n}")
            keys.add(key)
            identity = (split, code, r["policy"], r["lag_ms"])
            if series.setdefault(name, identity) != identity:
                raise ValueError("A series must retain one setup and split")
            if case_split.setdefault(code, split) != split:
                raise ValueError("Separate CT fixtures between fit and validation")
            rows.append(r)
    except csv.Error as exc:
        raise ValueError("Malformed measurement CSV") from exc
    if len({r["source"] for r in rows}) != 1 or set(case_split.values()) != set(SPLITS):
        raise ValueError("Use one source type, with both fit and validation cases")
    if len(series) > 128:
        raise ValueError("Split this calibration into at most 128 series per run")
    train = {r["channel"] for r in rows if r["split"] == "fit"}
    test = {r["channel"] for r in rows if r["split"] == "validation"}
    if not train <= test:
        raise ValueError("Every fitted channel needs independent validation samples")
    return rows


def optimize(rows, predictions, base):
    """Score only fit observations. One series/channel gets one weight in the sum."""
    fit = [r for r in rows if r["split"] == "fit"]
    counts = Counter((r["series"], r["channel"]) for r in fit)
    measured = np.array([r["value"] for r in fit])
    weights = np.array(
        [
            1 / (r["sigma"] ** 2 * counts[r["series"], r["channel"]] * len(counts))
            for r in fit
        ]
    )
    flow = np.array([r["channel"] == "flow_au_s" for r in fit])
    candidates = []
    for (resistance, stiffness), pred in predictions.items():
        x = np.array(pred, dtype=float)
        if x.shape != measured.shape or not np.isfinite(x).all():
            raise ValueError("Invalid prediction shape or value")
        info = float(np.sum(weights[flow] * x[flow] ** 2))
        gain = base.flow
        if info > 0:
            gain = float(
                np.clip(
                    np.sum(weights[flow] * x[flow] * measured[flow]) / info,
                    *LIMITS["flow"][:2],
                )
            )
        x[flow] *= gain
        loss = float(np.sum(weights * (measured - x) ** 2))
        candidates.append(
            dict(
                resistance=resistance,
                stiffness=stiffness,
                flow=gain,
                loss=loss,
                flow_observed=info > 0,
            )
        )
    loss = min(c["loss"] for c in candidates)
    ties = [
        c
        for c in candidates
        if math.isclose(c["loss"], loss, abs_tol=1e-12, rel_tol=1e-10)
    ]
    params = ("resistance", "stiffness", "flow")
    winner = min(
        ties, key=lambda c: sum((c[k] - getattr(base, k)) ** 2 for k in params)
    )
    ambiguous = [k for k in params if len({round(t[k], 9) for t in ties}) > 1]
    if not winner["flow_observed"] and "flow" not in ambiguous:
        ambiguous.append("flow")
    for k in ("resistance", "stiffness"):
        if len({c[k] for c in candidates}) == 1 and k not in ambiguous:
            ambiguous.append(k)
    return dict(
        parameters={k: winner[k] for k in params},
        loss=winner["loss"],
        candidates=candidates,
        ambiguous=ambiguous,
        at_limit=[k for k in params if winner[k] in LIMITS[k][:2]],
    )


def _design(e, rows, base, commands):
    plans = {}
    for r in rows:
        key = r["series"]
        if key in plans:
            continue
        code, lag = r["case"], r["lag_ms"] // 100
        if r["policy"] == "recorded":
            if not commands:
                raise ValueError(
                    "Recorded trials require --commands-dir with one SERIES.csv per run"
                )
            file = Path(commands) / (key + ".csv")
            if not file.is_file() or file.stat().st_size > 16384:
                raise ValueError("Missing or oversized tape for " + key)
            tape = read_tape(file.read_text())
        else:
            p = e.open(code, r["policy"], lag, rig=base)
            tape = [row["request"] for row in e.trace(p, 0)[1:]]
        plans[key] = dict(case=code, lag=lag, asset=e.asset(code), tape=tape)
    return plans


def _predict(e, plans, rig, rows):
    traces = {}
    result = []
    for r in rows:
        k = r["series"]
        if k not in traces:
            plan = plans[k]
            if e.asset(plan["case"]) != plan["asset"]:
                raise ValueError("Fixture changed during calibration")
            p = e.record(plan["case"], plan["lag"], rig, plan["tape"])
            traces[k] = e.trace(p, 0)
        result.append(float(traces[k][r["step"]][CHANNELS[r["channel"]]]))
    return result


def _candidate(payload):
    workspace, plans, base, rows, point = payload
    rig = replace(base, resistance=point[0], stiffness=point[1], flow=1.0)
    return point, _predict(Runtime(workspace), plans, rig, rows)


def _summary(errors):
    x = np.array(errors)
    return dict(
        n=len(x),
        mae=float(np.mean(np.abs(x))),
        rmse=float(np.sqrt(np.mean(x * x))),
        bias=float(np.mean(x)),
        max_abs=float(np.max(np.abs(x))),
    )


def verify_split(engine, rows):
    """An alias or reimport of the same L4 geometry must stay on one side."""
    seen = {}
    for code, split in sorted({(r["case"], r["split"]) for r in rows}):
        b = engine.lab.get(code).b
        identity = sha256(np.ascontiguousarray(b.labels == 23)).hexdigest()
        if seen.setdefault(identity, split) != split:
            raise ValueError("The same L4 geometry appears in both splits")


def report(raw, *, workspace, base=Rig(), grid=GRID, workers=4, commands=None):
    rows = parse(raw)
    engine = Runtime(workspace)
    verify_split(engine, rows)
    fit = [r for r in rows if r["split"] == "fit"]
    # Do not load any validation trajectory until the parameters are fixed.
    design = _design(engine, fit, base, commands)
    grid = sorted(set(grid) | {(base.resistance, base.stiffness)})
    jobs = [(workspace, design, base, fit, p) for p in grid]
    if workers == 1:
        predictions = dict(map(_candidate, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            predictions = dict(pool.map(_candidate, jobs))
    solution = optimize(rows, predictions, base)
    fitted = replace(base, **solution["parameters"])
    validation = [r for r in rows if r["split"] == "validation"]
    design.update(_design(engine, validation, base, commands))
    initial = _predict(engine, design, base, rows)
    predicted = _predict(engine, design, fitted, rows)
    # Verify the conditional linear-flow calculation against a full fresh solve.
    expected = predictions[fitted.resistance, fitted.stiffness]
    actual = [v for r, v in zip(rows, predicted, strict=True) if r["split"] == "fit"]
    projection = [
        v * (fitted.flow if r["channel"] == "flow_au_s" else 1.0)
        for r, v in zip(fit, expected, strict=True)
    ]
    if not np.allclose(actual, projection, rtol=1e-9, atol=1e-9):
        raise RuntimeError("A changed material factor alters the assumed flow relation")
    residuals = [
        dict(
            r,
            baseline=b,
            predicted=y,
            baseline_error=b - r["value"],
            error=y - r["value"],
            z=(y - r["value"]) / r["sigma"],
        )
        for r, b, y in zip(rows, initial, predicted, strict=True)
    ]
    metrics = {}
    counts = {}
    for split in SPLITS:
        subset = [r for r in residuals if r["split"] == split]
        counts[split] = dict(
            cases=len({r["case"] for r in subset}),
            series=len({r["series"] for r in subset}),
            points=len(subset),
        )
        metrics[split] = {}
        for name in sorted({r["channel"] for r in subset}):
            group = [r for r in subset if r["channel"] == name]
            metrics[split][name] = dict(
                baseline=_summary([r["baseline_error"] for r in group]),
                fitted=_summary([r["error"] for r in group]),
            )
    card = dict(
        format=FORMAT,
        engine=ENGINE,
        source=rows[0]["source"],
        input_sha256=sha256(raw.encode()).hexdigest(),
        counts=counts,
        metrics=metrics,
        base=base.data(),
        selection=solution,
        design={
            k: dict(
                case=r["case"],
                lag_ms=r["lag"] * 100,
                asset=r["asset"],
                tape_hash=evidence(r["tape"]),
            )
            for k, r in design.items()
        },
        interpretation="Synthetic material factors. A matched dataset cannot establish clinical accuracy.",
    )
    return dict(card=card, residuals=residuals, design=design, rig=fitted.data())


def save(result, destination):
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(mkdtemp(dir=dest.parent, prefix=".cal-"))
    try:
        (tmp / "rig.json").write_bytes(data(result["rig"]))
        (tmp / "residuals.csv").write_bytes(table(result["residuals"]))
        (tmp / "commands").mkdir()
        for key, plan in result["design"].items():
            (tmp / "commands" / (key + ".csv")).write_text(write_tape(plan["tape"]))
        hashes = {
            str(p.relative_to(tmp)): digest(p)
            for p in sorted(tmp.rglob("*"))
            if p.is_file()
        }
        (tmp / "fit.json").write_bytes(data(dict(result["card"], sha256=hashes)))
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
