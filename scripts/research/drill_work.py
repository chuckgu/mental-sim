"""CPU-only source records. Store cell streams locally and export aggregate physics."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
import math
import os
import numpy as np

from drillbench.studio.drill_source import Tape, cut_tape, drill, LEVELS
from drillbench.studio.cut import SECOND


def streams():
    for n in (3, 6):
        for ms in (2, 1):
            for tool in ("fluted", "diamond"):
                yield tool, n, ms


def label(burr, n, ms):
    return f"{burr}-{n}-{ms}"


def geometry(tape, n):
    """Reconstruct the minimum thickness without using Passage's height update."""
    grid = np.ones(tape.layers.shape)
    f = grid.reshape(-1)
    before = np.zeros(len(f), dtype=np.int64)
    for step, (i, j) in enumerate(
        zip(tape.offsets[:-1], tape.offsets[1:], strict=True)
    ):
        ix = tape.cells[i:j]
        if not len(ix):
            continue
        new = tape.left[i:j]
        # Counts detect double writes even for non-contiguous repeated indices.
        np.add.at(before, ix, 1)
        if np.any(before[ix] != 1) or np.any(new > f[ix]):
            raise ValueError("Duplicate or reversed removal")
        before[ix] = 0
        for event in tape.stops:
            if event.index == step:
                partial = grid.copy()
                partial.reshape(-1)[ix] += (new - f[ix]) * event.fraction
                if not (
                    grid.sum(axis=2).min() / n > event.target_mm - 1e-11
                    and math.isclose(
                        partial.sum(axis=2).min() / n, event.actual_mm, abs_tol=1e-10
                    )
                ):
                    raise ValueError("Incorrect remaining thickness")
        f[ix] = new
    if not (
        math.isclose(
            tape.summary["removed_mm3"],
            (1 - grid).sum() / n**3,
            abs_tol=1e-10,
            rel_tol=1e-11,
        )
        and math.isclose(
            tape.summary["min_remaining_mm"], grid.sum(axis=2).min() / n, abs_tol=1e-10
        )
    ):
        raise ValueError("Incorrect final geometry")


def check(tape, c):
    tape.verify()
    tool, n, ms = c
    s = tape.summary
    if not (
        (s["engine"], s["task"]) == SECOND
        and s["experiment"] == asdict(drill(tool))
        and (s["burr"], s["n"], s["controller_ms"]) == c
        and s["steps"] == len(tape.dt)
        and np.all(tape.layers <= 2)
        and tape.layers.shape[-1] == 6 * n
        and list(tape.layers.shape) == list(s["grid"])
        and tuple(x.target_mm for x in tape.stops) == LEVELS
        and all(
            0 < x.fraction <= 1
            and 0 <= x.index < len(tape.dt)
            and not x.jump
            and math.isclose(x.actual_mm, x.target_mm, abs_tol=1.0e-10)
            for x in tape.stops
        )
        and math.isclose(s["duration_s"], tape.dt.sum(), rel_tol=1.0e-11)
        and math.isclose(s["heat_j"], tape.heat.sum(), rel_tol=1.0e-11)
        and math.isclose(
            s["rotation_j"] + s["feed_j"],
            s["heat_j"] + s["kinetic_j"] + s["fracture_j"],
            rel_tol=1.0e-11,
        )
    ):
        raise ValueError("Invalid or incomplete version-two thermal source")
    for x in tape.stops:
        i, j = tape.offsets[x.index : x.index + 2]
        total = tape.heat[:i].sum() + tape.heat[i:j].sum() * x.fraction
        if not (
            math.isclose(total, x.heat_j, rel_tol=1.0e-11)
            and math.isclose(
                tape.dt[: x.index].sum() + tape.dt[x.index] * x.fraction,
                x.time_s,
                rel_tol=1.0e-11,
            )
        ):
            raise ValueError("Inconsistent thickness event")
    geometry(tape, n)
    return dict(**s, stream=tape.digest(), stops=[asdict(r) for r in tape.stops])


def compare_drive(tape, n, ticks):
    """Reintegrate sparse updates against every dense, uninstrumented workpiece."""
    tape.verify()
    f = np.ones(tape.layers.shape)
    done = first = last = opened = 0
    onset = stage = first_empty = None
    height = np.full(f.shape[0] * f.shape[1], f.shape[2] / n)
    residual = None
    errors = np.zeros(3)
    for phase, k, through, cut, wear in ticks:
        if done >= len(tape.dt) or tape.dt[done] != cut.dt_s:
            raise ValueError("Different mechanical clock")
        a, b = tape.offsets[done : done + 2]
        ids = tape.cells[a:b]
        old = f.ravel()[ids]
        if np.any(old < 1.0e-13):
            raise ValueError("Updated an empty cell")
        f.ravel()[ids] = tape.left[a:b]
        np.add.at(height, ids // f.shape[2], (tape.left[a:b] - old) / n)
        depth = max(0.0, float(height.min()))
        if first_empty is None and depth < 1.0e-8:
            first_empty = done + 1
        delta = [
            np.max(np.abs(f - (1.0 - wear))),
            abs(tape.heat[a:b].sum() - cut.heat_j),
            abs((old - f.ravel()[ids]).sum() / n**3 - cut.removed_mm3),
        ]
        errors = np.maximum(errors, delta)
        done += 1
        if phase == "sweep" and k == 1:
            first = done
        if through and onset is None:
            onset, stage = done, phase
        if phase in ("sweep", "layer"):
            last = done
            residual = depth
            if through and not opened:
                opened = done
    if done != len(tape.dt) or not first or not np.all(errors < 1.0e-11):
        raise ValueError("Ordinary drive and recorded cuts differ")
    return dict(
        steps=done,
        first_pass=first,
        endpoint=opened or last,
        opened=bool(opened),
        last_sweep_s=float(tape.dt[:last].sum()),
        last_sweep_mm=residual,
        opening_phase=stage,
        opening_s=float(tape.dt[:onset].sum()) if onset else None,
        opening_step=onset,
        first_empty_step=first_empty,
        fill_max=float(errors[0]),
        heat_max_j=float(errors[1]),
        volume_max_mm3=float(errors[2]),
    )


def replay(tape, c):
    from drillbench.studio.sweep import Sweep, Script, path

    tool, n, ms = c
    case = drill(tool)
    world = Sweep(case, h=1 / n, dt=0.001 * ms)
    grid = world.grid
    region = tuple(
        slice(int(v.min()), int(v.max()) + 1) for v in np.nonzero(grid.solid)
    )
    if not np.array_equal(grid.layers[region], tape.layers):
        raise ValueError("Different initial workpiece")
    script = Script(path(case))

    def ticks():
        for action, phase, k in script(world):
            for row in world.intervals(action):
                yield (
                    phase,
                    k,
                    world.through is not None,
                    row.sample.cut,
                    grid.wear[region],
                )

    result = compare_drive(tape, n, ticks())
    if not (
        script.complete
        and result["opening_step"] == result["first_empty_step"]
        and grid.elapsed == tape.summary["duration_s"]
        and grid.heat_j == tape.summary["heat_j"]
    ):
        raise ValueError("Incomplete path or different work")
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--only", choices=[label(*c) for c in streams()])
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Repeat all paths without WorkMeter and save the independent checks",
    )
    args = parser.parse_args()
    if args.replay and args.out and args.replay.resolve() == args.out.resolve():
        parser.error("Use different paths for the source and audit")
    if args.only and (args.out or args.replay):
        parser.error("Export the complete design")
    args.folder.mkdir(exist_ok=True, parents=True)
    rows = []
    audit = []
    for c in streams():
        key = label(*c)
        if args.only and args.only != key:
            continue
        p = args.folder / (key + ".npz")
        if not (args.out or args.replay) and not p.exists():
            print("start", key, flush=True)
            temp = p.with_suffix(".tmp")
            record = cut_tape(*c)
            check(record, c)
            record.save(temp)
            os.replace(temp, p)
        tape = Tape.load(p)
        saved = check(tape, c)
        if args.replay:
            audit.append(dict(label=key, stream=saved["stream"], **replay(tape, c)))
        rows.append(saved)
        print(
            "checked", key, saved["stream"][:16], round(saved["heat_j"], 4), flush=True
        )
    if args.replay:
        args.replay.write_text(json.dumps(audit, allow_nan=False, indent=2) + "\n")
    if args.out:
        args.out.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
