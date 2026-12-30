"""Lavage /3 paired clock study. Generate the same arms sequentially or by prefix.

Only labelled synthetic coupons. A clock phase perturbs the geometry sampling
schedule. It is not an independent patient or a measurement of clinical risk.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev, median
import json
import math

from drillbench.studio.lavage import ACCESS_CHOICES, DEFAULT_ACCESS
from drillbench.studio.wet_variation import VARIATIONS

PHASES = tuple(range(10))
PATHS = ("narrow", "sweep")
GRIDS = (3, 6)


@dataclass(frozen=True, slots=True)
class Case:
    path: str
    n: int
    choice: str
    phase: int
    withdraw: bool = True
    half: bool = False
    variation: str = "base"

    @property
    def label(self):
        return "-".join(
            (
                self.path,
                str(self.n),
                self.choice,
                str(self.phase),
                "lift" if self.withdraw else "hold",
                "fine" if self.half else "regular",
                self.variation,
            )
        )


GRID_CLOCKS = (0, 3, 6)
ADDITIONAL = tuple(range(10, 20))
GATES = (
    "mean_transmission",
    "end_floor_visible",
    "mean_transmission_q1",
    "end_floor_visible_q1",
)


def design(group):
    if group not in ("controls", "grid", "time", "release"):
        raise ValueError("Unknown study arm")
    for phase in GRID_CLOCKS if group == "grid" else PHASES:
        for path in PATHS:
            if group == "controls":
                for choice in ACCESS_CHOICES:
                    for lift in (True, False):
                        yield Case(path, 3, choice, phase, withdraw=lift)
            elif group == "grid":
                for choice in ACCESS_CHOICES:
                    yield Case(path, 6, choice, phase)
            elif group == "time":
                yield Case(path, 3, "inside", phase, half=True)
            else:
                for variation in VARIATIONS:
                    if variation != "base":
                        yield Case(path, 3, "inside", phase, variation=variation)


def timing(case):
    dt = 0.0005 if case.half else 0.001
    if case.phase in PHASES:
        k = case.phase
    elif case.phase in ADDITIONAL and case.n == 3:
        k = case.phase - 10 + 0.5
    else:
        raise ValueError("Unknown clock phase")
    return replace(
        DEFAULT_ACCESS,
        pitch=1 / case.n,
        step_s=dt,
        flow_s=10 * dt,
        coupling_s=dt,
        offset_s=k / (2000 if case.half else 1000),
    )


def stats(values):
    observed = [v for v in values if v is not None]
    if not all(math.isfinite(v) for v in observed):
        raise ValueError("Non-finite observation")
    return dict(
        n=len(observed),
        mean=mean(observed) if observed else None,
        sd=stdev(observed) if len(observed) > 1 else None,
    )


def recovery(values):
    """Censored time sorts beyond every finite event. Never average successes."""
    observed = sorted(t for t in values if t is not None)
    n, k = len(values), len(observed)
    if not n or not all(math.isfinite(t) and t >= 0 for t in observed):
        raise ValueError("Invalid recovery time")
    return dict(
        recovered=k,
        attempts=n,
        median_s=median(observed + [math.inf] * (n - k)) if k * 2 > n else None,
        median_lower_bound_s=observed[-1] if k * 2 == n else None,
        minimum_s=observed[0] if k else None,
        maximum_s=observed[-1] if k == n else None,
    )


def optics(full, half):
    d = [
        (y - x) * 100
        for x, y in zip(full, half, strict=True)
        if x is not None and y is not None
    ]
    delta = stats(d)
    return dict(
        full=stats(full),
        half=stats(half),
        delta_pp=delta,
        max_abs_pp=max(map(abs, d), default=None),
        within=len(d) == len(full)
        and len(d) >= 8
        and abs(delta["mean"]) <= 2 + 1.0e-12,
    )


def checkpoint(folder, version, case, compute):
    dest = Path(folder) / (case.label + ".json")
    if dest.exists():
        value = json.loads(dest.read_text())
        if value.get("profile") != version or value.get("case") != asdict(case):
            raise RuntimeError("Incompatible checkpoint")
        return value["row"]
    row = compute()
    temp = dest.with_suffix(".part")
    temp.write_text(
        json.dumps(dict(profile=version, case=asdict(case), row=row), allow_nan=False)
        + "\n"
    )
    temp.replace(dest)
    return row


def check(group, rows):
    if group == "controls":
        for case, row in rows.items():
            if case.phase not in PHASES:
                continue  # Conditional repeats need not be selected for both tails.
            mate = replace(case, withdraw=not case.withdraw)
            if mate not in rows:
                raise RuntimeError("Missing control pair")
            if rows[mate]["prefix"] != row["prefix"]:
                raise RuntimeError("Different pre-withdrawal history")


def summarize(rows):
    if len(rows) not in (len(GRID_CLOCKS), len(PHASES), len(PHASES) + len(ADDITIONAL)):
        raise ValueError("Expected all clock phases")

    def column(key):
        return [r[key] for r in rows]

    result = {}
    optical_fields = (*GATES, "cut_transmission", "cut_transmission_q1")
    for field in optical_fields:
        result[field] = optics(column(field), column("half_" + field))
    for field in (
        "after_clear_s",
        "recovery_s",
        "half_after_clear_s",
        "half_recovery_s",
        "after_clear_s_q1",
        "recovery_s_q1",
        "half_after_clear_s_q1",
        "half_recovery_s_q1",
    ):
        times = [None if r["failure"] else r[field] for r in rows]
        result[field] = recovery(times)
    for field in (
        "floor_mm3",
        "roof_mm3",
        "max_roof_mm3",
        "aspirated",
        "corrections",
        "end_floor_cover",
        "end_floor_haze",
        "wall_s",
        "wall_per_sim_s",
        "end_floor_open",
        "mineral_on_tool_mm3",
        "active_s",
        "occluded_s",
        "travel_mm",
        "contacts",
        "contact_s",
    ):
        result[field] = stats(column(field))
    for label, phase, key in (
        ("volume_ml", "water_ml", "aspirated"),
        ("aspirated_mm3", "mineral_mm3", "aspirated"),
        ("marrow_mm3", "marrow_mm3", "aspirated"),
    ):
        result[label] = stats([r[phase][key] for r in rows])
    result["collisions"] = sum(1 for r in rows if r["failure"])
    result["sampling_warning"] = not all(result[k]["within"] for k in GATES)
    return result


def diagnostic(cell):
    return {
        k: optics([r[k] for r in cell], [r["half_" + k] for r in cell]) for k in GATES
    }


def additions(rows, group="controls"):
    """Inspect the original phases once. No performance field influences allocation."""
    required = set(design(group))
    if not required.issubset(rows):
        raise ValueError("First pass incomplete")
    if group == "grid":
        return []
    extra = []
    for key in design(group):
        if key.phase:
            continue
        first = diagnostic([rows[replace(key, phase=k)] for k in PHASES])
        if any(
            m["delta_pp"]["n"] == len(PHASES) and not m["within"]
            for m in first.values()
        ):
            extra.extend(replace(key, phase=k) for k in ADDITIONAL)
    return extra


def layout(group, rows):
    expected = set(design(group))
    extra = set(additions(rows, group))
    if expected | extra != rows.keys():
        raise ValueError("Missing or unplanned trials")
    check(group, rows)
    entries = []
    first = GRID_CLOCKS if group == "grid" else PHASES
    for key in design(group):
        if key.phase != 0:
            continue
        repeat = replace(key, phase=ADDITIONAL[0]) in extra
        phases = first + (ADDITIONAL if repeat else ())
        cases = [replace(key, phase=k) for k in phases]
        cell = [rows[k] for k in cases]
        params = asdict(key)
        del params["phase"]
        summary = summarize(cell)
        first_pass = diagnostic(cell[: len(first)])
        entries.append(
            dict(
                **params,
                offset_us=[round(timing(k).offset_s * 1e6) for k in cases],
                repeated=repeat,
                first_pass=first_pass,
                stats=summary,
                measurements=cell,
            )
        )
    return dict(
        group=group,
        attempts=len(rows),
        primary_attempts=len(expected),
        extra_attempts=len(extra),
        clock=first,
        checks=GATES,
        max_material_relative=max(r["max_material_relative"] for r in rows.values()),
        max_flow_relative=max(
            max(r["max_flow_relative"], r["water_ml"]["relative"])
            for r in rows.values()
        ),
        warnings=sum(1 for cell in entries if cell["stats"]["sampling_warning"]),
        cells=entries,
    )


def profile():
    """Identify the equations and device, excluding workspace and paths."""
    from drillbench.engine import wp
    from drillbench.studio import (
        bath,
        capacity,
        cannula,
        cloud,
        lavage,
        mixture,
        current,
        reflection,
    )
    from drillbench.studio import (
        suspension,
        momentum,
        outlet,
        particles,
        saline,
        visibility,
        turbidity,
        wet,
        wet_variation,
    )
    from drillbench.studio import (
        sweep,
        servo,
        lamina,
        milling,
        cut,
        fragments,
        population,
        thermal,
        contact_law,
    )
    from . import wash_runner, wash_branch

    modules = (
        bath,
        capacity,
        cannula,
        cloud,
        lavage,
        mixture,
        current,
        reflection,
        suspension,
        momentum,
        outlet,
        particles,
        saline,
        visibility,
        turbidity,
        wet,
        wet_variation,
        sweep,
        servo,
        lamina,
        milling,
        cut,
        fragments,
        population,
        thermal,
        contact_law,
        wash_runner,
        wash_branch,
    )
    source = sha256()
    for module in modules:
        source.update(Path(module.__file__).read_bytes())
    return dict(
        engine=wet.MIXED,
        task=wet.ACCESS_TASK,
        optics=visibility.OPTICS,
        source=source.hexdigest(),
        warp=wp.__version__,
        device=wp.get_device().name,
        settings=asdict(DEFAULT_ACCESS),
    )
