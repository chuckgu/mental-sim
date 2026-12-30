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


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--only", choices=[label(*c) for c in streams()])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.only and args.out:
        parser.error("Export the complete design")
    args.folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for c in streams():
        key = label(*c)
        if args.only and args.only != key:
            continue
        p = args.folder / (key + ".npz")
        if not args.out and not p.exists():
            print("start", key, flush=True)
            temp = p.with_suffix(".tmp")
            record = cut_tape(*c)
            check(record, c)
            record.save(temp)
            os.replace(temp, p)
        saved = check(Tape.load(p), c)
        rows.append(saved)
        print(
            "checked", key, saved["stream"][:16], round(saved["heat_j"], 4), flush=True
        )
    if args.out:
        args.out.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
