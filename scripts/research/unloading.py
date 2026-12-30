"""Audit the frozen /1 episodes at zero gauge pressure, without re-simulating."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import math

from drillbench.studio.bleed import Observation, indicated, reference
from drillbench.studio.wound import Lesion
from drillbench.studio.hydraulics import Circuit
from .ledgers import verify_fluid, verify_ports

from . import pressure_hold
from .bleed_study import audit, design, fingerprint


def at_release(lesion, trace):
    """Hold terminal exposure fixed. This counterfactual is not a drain transient."""
    p = Lesion(**lesion)
    if not trace:
        raise ValueError("Empty exposure history")
    for row in trace:
        area = row["wall_mm2"]
        lumen = row["vein_open"]
        pressure = row["pressure_mmhg"]
        if (
            type(lumen) is not bool
            or (lumen and not p.vein)
            or not (math.isfinite(area) and area >= 0)
            or not (math.isfinite(pressure) and pressure >= 0)
        ):
            raise ValueError("Inconsistent exposure")
        g = area * p.k + int(lumen) / p.resistance
        actual = g * max(0.0, p.pressure_mmhg - pressure)
        if not math.isclose(
            row["blood_ml_min"], actual, rel_tol=1.0e-9, abs_tol=1.0e-12
        ):
            raise ValueError("Rate disagrees with pressure and exposed conductance")
    return dict(
        end_mmhg=pressure,
        end_ml_min=row["blood_ml_min"],
        exposed_mm2=area,
        vein_open=lumen,
        latent_bleed_ml_min=g * p.pressure_mmhg,
        pressure_suppressed=bool(g > 0 and p.pressure_mmhg > 0 and actual == 0.0),
    )


def replay(case, trace):
    """Re-issue each command from its preceding public observation."""
    if isinstance(case, pressure_hold.Supplement):
        decide = pressure_hold.Hold()
    else:
        decide = reference(case.path, vacuum=case.vacuum, respond=case.respond)
    logged = pressure_hold.main_actions(trace)
    for i, row in enumerate(trace):
        obs = Observation(**row["observation"])
        if (
            obs.time_s != row["time_s"]
            or obs.mouth_mm != row["mouth_mm"]
            or obs.height_cm != row["height_cm"]
            or obs.drill_stopped != (row["actual_rpm"] == 0.0)
            or obs.pressure_mmhg != (row["pressure_mmhg"] if case.sensor else None)
            or any(
                getattr(obs, k) != indicated(row[k])
                for k in ("inlet_ml_min", "portal_ml_min", "suction_ml_min")
            )
        ):
            raise ValueError("Public observation differs from the stored sensors")
        if i < len(logged):
            command = asdict(decide(obs))
            if json.loads(json.dumps(command)) != logged[i]:
                raise ValueError("Command differs from observer replay")
    return len(logged)


def _rays(view, opened):
    """For each open ray 0 <= a,b <= 1 implies a+b-1 <= ab <= min(a,b)."""
    components = [view[k] for k in ("dust", "blood", "combined")]
    if not 0 <= opened <= 1 or any(len(v) != 3 for v in components):
        raise ValueError("Expected a shared RGB aperture")
    for a, b, c in zip(*components, strict=True):
        if not (
            0.0 <= min(a, b, c) <= max(a, b, c) <= opened + 1.0e-7
            and a + b - opened - 1.0e-7 <= c <= min(a, b) + 1.0e-7
        ):
            raise ValueError("Channels disagree with the open ray count")


def sight(summary, trace):
    """Independently reconstruct sustained joint visibility, keeping a single clear sample."""
    if not trace:
        raise ValueError("Empty optical trace")
    result = dict(floor_rays=trace[-1]["floor_rays"], open_rays=trace[-1]["open_rays"])
    clear = summary["cleared_s"]
    for tag in ("", "_q1"):
        start = delay = longest = None
        count = 0
        for row in trace:
            t = row["time_s"]
            field = row["field" + tag]
            floor = row["floor" + tag]
            _rays(field, 1.0)
            n = row["floor_rays"]
            if n < 0 or (floor is None) != (n == 0) or not 0 <= row["open_rays"] <= n:
                raise ValueError("Inconsistent reference aperture")
            if floor is not None:
                _rays(floor, row["open_rays"] / n)
            if clear is None or t < clear - 1.0e-8:
                continue
            if floor is None or floor["combined"][1] < 0.90:
                start = None
                continue
            count += 1
            if start is None:
                start = t
            longest = max(longest or 0.0, t - start)
            if delay is None and t - start >= 0.3 - 1.0e-8 and not summary["failure"]:
                delay = start - summary["off_s"]
        saved = summary["combined" + tag + "_recovery_s"]
        if delay != saved and (
            delay is None
            or saved is None
            or not math.isclose(delay, saved, abs_tol=1.0e-8)
        ):
            raise ValueError("Sustained visibility disagrees with recovery")
        result.update(
            {
                "field_rgb" + tag: field,
                "floor_rgb" + tag: floor,
                "clear_samples" + tag: count,
                "longest_s" + tag: longest,
            }
        )
    return result


def collect(folder, cases, version):
    for case in cases:
        record = json.loads((folder / (case.key + ".json")).read_text())
        s = audit(record, case, version)
        if ("terminal_action" in record["trace"][-1]) != (
            s["hemostasis_s"] is not None
        ):
            raise ValueError("Inconsistent handoff")
        yield dict(
            key=case.key,
            digest=s["trace_digest"],
            time_s=s["time_s"],
            commands=replay(case, record["trace"]),
            sight=sight(s, record["trace"]),
            audit=verify_fluid(record["trace"], case.compliance),
            port_errors=verify_ports(
                record["trace"], Circuit(compliance=case.compliance)
            ),
            **at_release(s["lesion"], record["trace"]),
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    version = fingerprint()
    later = dict(
        engine_design=version,
        policy=sha256(Path(pressure_hold.__file__).read_bytes()).hexdigest(),
    )
    data = dict(
        task="l4-bleed/1",
        pressure_mmhg=0.0,
        original=list(collect(opts.original, design(), version)),
        supplementary=list(
            collect(opts.supplement, pressure_hold.supplements(), later)
        ),
    )
    with opts.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
