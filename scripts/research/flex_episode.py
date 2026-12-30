"""Intact synthetic blocks. Diagnostic loading only, no policy selection."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import math

import numpy as np

from drillbench.studio.cannula import PORTAL
from drillbench.studio.contact_window import ENGINE, TASK, WindowTask
from drillbench.studio.current import FREE
from drillbench.studio.lamina import RADIUS
from drillbench.studio.laminotomy import Case, Command, PLAN, Motion, Report
from drillbench.studio.occult import Control
from drillbench.studio.wound import Lesion

from .laminotomy_study import sources
from .wash_runner import digest

DRY = Lesion(8.3, k=3.0e-5, vein=False)
PARK = (-3.0, 3.0, 3.15)
ABOVE = (0.0, 0.0, 3.4)
DOWN = (0.0, 0.0, -6.86)
CASES = {
    "burr-dura": Case(below="dura", lesion=DRY),
    "burr-ligament": Case(below="ligament", lesion=DRY),
    "burr-dura-blood": Case(below="dura"),
    "tube-dura": Case(below="dura", lesion=DRY),
}


def course(name):
    """Matched entry. The two load targets use the known setup of the fixture."""
    a, b = PLAN.line_mm
    tube = name == "tube-dura"
    depth = 6.49 if tube else 6.13
    legs = [
        ("approach", a, -0.1, 6.0, 3),
        ("enter", a, depth, 2.0, 38),
        ("widen", b, depth, 2.0, 20),
    ]
    if tube:
        legs.extend(
            [
                ("cross", (0.8, -0.8), depth, 2.5, 9),
                ("cross", (-0.8, 0.8), depth, 2.5, 12),
                ("centre", (0.0, 0.0), depth, 2.0, 7),
            ]
        )
        b = (0.0, 0.0)
    else:
        dura = CASES[name].below == "dura"
        legs.append(("load", b, 6.9 if dura else 7.9, 2.0, 5 if dura else 9))
    legs.append(("lift", b, -1.5, 6.0, 17))
    for phase, p, depth, speed, count in legs:
        for _ in range(count):
            yield Command(Motion((*p, RADIUS - depth), speed, PLAN.rpm), note=phase)


def next_tube(state, tip, mouth):
    """Make one move at a time. Stop trying at the caller's fixed deadline."""
    if state == 0:
        return int(math.dist(tip, PARK) <= 0.025)
    goal = (PORTAL, ABOVE, DOWN, DOWN, ABOVE, PORTAL)[state]
    return state + int(math.dist(mouth, goal) <= 1.0e-7)


def move(state):
    goal = (PORTAL, ABOVE, DOWN, DOWN, ABOVE, PORTAL)[state]
    phase = ("park", "above", "enter tube", "aspirate", "withdraw", "return")[state]
    return Command(
        Motion(PARK, 6.0, 0.0),
        Control(mouth_mm=goal, valve=state in (2, 3), vacuum_mmhg=-20.0),
        phase,
    )


def opened(original, kind, velocity):
    """Only resolved liquid centres inside the *original* tissue count."""
    speeds = np.linalg.norm(velocity[original & (kind == FREE)], axis=1)
    return len(speeds), float(speeds.max(initial=0.0))


def paired_view(env, observation):
    """Freeze camera, instruments, bone, particles, blood, lighting and clock."""
    actual = observation.image
    camera = env._eye
    skin = camera.soft
    window = env.window
    try:
        camera.soft = window.parts(env.entry.bath.fluid.box, window.body.rest)
        reference = camera()
    finally:
        camera.soft = skin
    diff = np.abs(actual.astype(np.int16) - reference)
    return dict(
        pixels=int(np.count_nonzero(np.any(diff, axis=2))),
        maximum=int(diff.max()),
        absolute_rgb=int(diff.sum()),
    )


def measure(env, obs):
    b = env.entry.bath
    f = b.fluid
    row = env.trace[-1]
    if not env.done:
        if not np.array_equal(b.points, env.window.body.x):
            if np.max(abs(b.points - env.window.body.x)) > 1.0e-8:
                raise RuntimeError("Surface out of sync")
        if not np.array_equal(f.solid.numpy().astype(bool), b._stock(b.tick())):
            raise RuntimeError("Stale wet boundary")
    cells, speed = opened(b.original, f.kind.numpy(), f.velocity.numpy())
    return dict(
        time_s=obs.time_s,
        wet=cells,
        speed_mm_s=speed,
        changed=int(np.count_nonzero(b.soft ^ b.original)),
        pose_mm=obs.tip_mm,
        mouth_mm=obs.mouth_mm,
        pressure_mmhg=row["pressure_mmhg"],
        open_fraction=b.last_flow.open_fraction,
        suction_ml_min=row["suction_ml_min"],
        pose_error_mm=b.mouth_error_mm,
        view=paired_view(env, obs) if not env.done else None,
    )


def protocol(name, *, build=WindowTask):
    window = build(CASES[name])
    b = window.entry.bath
    diagnostics = []
    tube = name == "tube-dura"
    state = 0
    for command in course(name):
        obs = window.step(command)
        row = window.trace[-1]
        if row["deformation"]["peak_mm"] > 1.0e-5 or len(window.trace) == 2:
            diagnostics.append(measure(window, obs))
        if len(window.trace) % 10 == 1:
            print(
                name,
                obs.time_s,
                command.note,
                b.cloud.end,
                round(window.opened_mm2, 3),
                flush=True,
            )
        if window.done:
            break
    if tube:
        for _ in range(24):
            if state == 6 or window.done:
                break
            obs = window.step(move(state))
            if state >= 2:
                diagnostics.append(measure(window, obs))
            state = next_tube(state, obs.tip_mm, obs.mouth_mm)
    if not window.done:
        window.step(Report("handoff"))
    r = window.result()
    ledger = r["ledger"]
    tissue = r["tissue"]
    balances = [
        ledger[k]
        for k in ("max_material_relative", "relative_flow", "max_flow_relative")
    ]
    balances.extend(ledger["blood"][k] for k in ("relative", "dose_error"))
    if (
        max(balances) > 1.0e-6
        or tissue["min_j"] <= 0
        or tissue["max_balance_n"] > 1.0e-6
    ):
        raise RuntimeError("Unresolved contact or fluid balance")
    samples = [s for s in diagnostics if s["view"] is not None]
    first = samples[0]
    if first["view"]["pixels"] or first["wet"] or first["changed"]:
        raise RuntimeError("Initial shape mismatch")
    final = {
        k: r[k]
        for k in (
            "task",
            "engine",
            "time_s",
            "through_s",
            "opened_mm2",
            "removed_mm3",
            "end",
            "verdict",
            "harm",
            "tissue",
            "peak_n",
            "blood_ml",
            "wall_s",
        )
    }
    final.update(
        tube_stage=state if tube else None,
        water_max_relative=max(balances[1:3]),
        blood_max_relative=max(balances[3:]),
        solids_max_relative=balances[0],
        packets=ledger["packets"],
        tube_obstructed_s=ledger["contact_s"],
        occluded_s=ledger["occluded_s"],
        changed_pixels=max(s["view"]["pixels"] for s in samples),
        peak_rgb_delta=max(s["view"]["maximum"] for s in samples),
        peak_wet_cells=max(s["wet"] for s in samples),
        wet_speed_mm_s=max(s["speed_mm_s"] for s in samples),
        measured_s=[s["time_s"] for s in samples],
        trace_digest=digest(window.trace),
    )
    return dict(summary=final, measurements=diagnostics, trace=window.trace)


def profile():
    from drillbench.engine import wp

    files = sources("scripts.research.flex_episode")
    return dict(
        task=TASK,
        engine=ENGINE,
        code=digest({k: sha256(v).hexdigest() for k, v in files.items()}),
        warp=wp.__version__,
        device=wp.get_device().name,
        cases={n: asdict(v) for n, v in CASES.items()},
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    stamp = profile()
    summary = {}
    for name in CASES:
        p = args.folder / (name + ".json")
        if not p.is_file() and not args.out:
            print("start", name, flush=True)
            value = dict(profile=stamp, **protocol(name))
            tmp = p.with_suffix(".part")
            tmp.write_text(json.dumps(value, allow_nan=False))
            tmp.rename(p)
        q = json.loads(p.read_text())
        r = q["summary"]
        if q["profile"] != stamp or digest(q["trace"]) != r["trace_digest"]:
            raise ValueError("Mismatched experiment")
        summary[name] = r
        print(
            name,
            r["end"],
            r["verdict"],
            r["tissue"]["peak_mm"],
            r["peak_wet_cells"],
            r["changed_pixels"],
            round(r["wall_s"], 1),
            flush=True,
        )
    if args.out:
        args.out.write_text(
            json.dumps(dict(profile=stamp, records=summary), allow_nan=False, indent=2)
            + "\n"
        )


if __name__ == "__main__":
    main()
