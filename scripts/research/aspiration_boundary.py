"""Repeat every contact disagreement with finer clocks at both quadratures."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
from .aspiration_study import Case, design, run, check
from drillbench.studio.surface_aspiration import TASK, ENGINE


def select(rows):
    planned = list(design())
    if [r["case"] for r in rows] != list(map(asdict, planned)):
        raise ValueError("Need all three arms for every original setting")
    return [
        c.base
        for i, c in enumerate(planned)
        if i % 3 == 0 and len({r["contact"] for r in rows[i : i + 3]}) > 1
    ]


def cases(keys):
    for k in keys:
        for q in (1, 2):
            for i in range(6):
                yield Case(*k, dt_us=250 / 2**i, quadrature=q)


def crossed(keys):
    """Exchange the sampling, holding the physical plane of the original trial."""
    from dataclasses import replace
    from drillbench.studio.surface_modes import TissueSurface

    tops = {}
    for c in cases(keys):
        if c.name not in tops:
            tops[c.name] = {q: TissueSurface(c.name, quadrature=q).top for q in (1, 2)}
        h = tops[c.name]
        q = 3 - c.quadrature
        yield replace(
            c, quadrature=q, clearance_mm=c.clearance_mm + h[c.quadrature] - h[q]
        )


def refinement(keys):
    """Follow-up after a contact reversal at the smallest original interval."""
    from dataclasses import replace

    for c in [*cases(keys), *crossed(keys)]:
        if c.dt_us == 7.8125:
            for i in (1, 2, 3):
                yield replace(c, dt_us=c.dt_us / 2**i)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--quadrature", choices=(1, 2), type=int)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--crossed-only",
        action="store_true",
        help="Only add the second physical-height comparison",
    )
    p.add_argument(
        "--refine",
        type=int,
        choices=range(4),
        help="Compute only one finer series (original 0,1 or crossed 2,3)",
    )
    args = p.parse_args()
    if args.out and (args.quadrature or args.crossed_only or args.refine is not None):
        p.error("Collect both quadratures together")
    args.directory.mkdir(exist_ok=True, parents=True)
    raw = args.archive.read_bytes()
    archive = json.loads(raw)
    if (archive["engine"], archive["task"]) != (ENGINE, TASK):
        raise ValueError("Not the pressure and surface experiment")
    rows = []
    keys = select(archive["cases"])
    original = list(cases(keys))
    for i, c in enumerate(original + list(crossed(keys)) + list(refinement(keys))):
        if args.refine is not None and (
            i < 2 * len(original) or (i - 2 * len(original)) // 3 % 4 != args.refine
        ):
            continue
        if args.crossed_only and i < len(original):
            continue
        if args.quadrature and args.quadrature != c.quadrature:
            continue
        path = args.directory / f"{i:03d}.json"
        if args.out:
            r = json.loads(path.read_text())
            check(r, c, surface=True)
            rows.append(r)
        else:
            r = run(c, surface=True)
            check(r, c, surface=True)
            print(
                i,
                c.dt_us,
                c.quadrature,
                r["onset_ms"],
                r["hold_suction_ml"],
                flush=True,
            )
            path.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    if args.out:
        args.out.write_text(
            json.dumps(
                dict(
                    schema="drillbench.approach-time/1",
                    source=hashlib.sha256(raw).hexdigest(),
                    cases=rows[: len(original)],
                    crossed=rows[len(original) : 2 * len(original)],
                    finer=rows[2 * len(original) :],
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
