"""Reproduce the published development checkpoint under the original ideal view.

The original study checked for a fully open area after withdrawing the burr.
Only this comparison makes that area available before the end of an episode.
No test patient, actual CT error or change of the observation model enters it.

python -m scripts.research.dry_lamina_check --workers 4 --out .build/dry-first.json
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict
from functools import cache
import json
from multiprocessing import get_context
from pathlib import Path
import sys

from drillbench.studio import dry_lamina as ct, laminotomy_four as four
from . import dry_policy, laminotomy_laminae as shape
from .laminotomy_riding import Watching

BASE = ct.ROOT / shape.saved("development")
WAYS = ("level", "tilted")
TOLERANCE_MM = 0.002


def reference():
    return [r for r in json.loads(BASE.read_text())["rows"] if r["way"] in WAYS]


class Ideal(ct.Lamina):
    def reach_mm(self):
        return self._deep_mm


@cache
def sites():
    return ct.catalog()


def compare(row):
    place = sites()[row["site"]]
    if row["way"] not in WAYS or any(row[k] != v for k, v in asdict(place).items()):
        raise ValueError("Outside the development comparison")
    case = four.Case(seed=place.net, breath_mm=row["breath_mm"], breath_at=row["at"])
    with redirect_stdout(sys.stderr):
        env = Ideal(ct.Specimen(case, place, ct.Reading.exact(place)))

        # The same layer controller, wrist noise and inspection checkpoint
        # as the published experiment. Stop before any widening command.
        class Reference(dry_policy.Policy):
            def __init__(self):
                self.inner = shape.Shaped(env, place, row["way"])
                self.act = Watching(self.inner)

        act = Reference()
        o = env.observe()
        while not env.done:
            action = act(o)
            if act.inner.first is not None:
                break
            o = env.step(action)
    if act.inner.first is None:
        raise ValueError(f"Inspection not reached on {place.site} ({env.end})")
    depth, area = act.inner.first
    return dict(
        site=place.site,
        way=row["way"],
        breath_mm=row["breath_mm"],
        at=row["at"],
        reference_mm=row["first_mm"],
        depth_mm=depth,
        difference_mm=depth - row["first_mm"],
        area_mm2=area,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for row in pool.map(compare, reference()):
            print(
                row["site"],
                row["way"],
                row["breath_mm"],
                row["at"],
                row["difference_mm"],
                flush=True,
            )
            rows.append(row)
    data = dict(
        source=ct.SOURCE,
        license=ct.LICENSE,
        reference=BASE.name,
        tolerance_mm=TOLERANCE_MM,
        rows=rows,
    )
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if any(abs(r["difference_mm"]) > TOLERANCE_MM for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
