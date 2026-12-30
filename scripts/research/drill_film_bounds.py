"""Fixed film sensitivities on the same drive and cooling clocks as drill_series."""

from argparse import ArgumentParser
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from drillbench.studio.drill_heat import Spec, Bath
from drillbench.studio.drill_source import Tape
from . import drill_work as work, drill_series as study


def design():
    h = [(1000, 1000), *product((3000, 10000, 30000), (1000, 4500))]
    return [
        (tool, Spec(Bath(a, 2.0, q, after_w_m2k=b)))
        for tool, q, (a, b) in product(study.TOOLS, (150.0, 0.0), h)
    ]


def reference(tool, cfg):
    return study.base(tool, "flow" if cfg.bath.flow_ml_min else "still")


def check(packet, stops, tool, cfg):
    if packet["tool"] != tool or packet["config"] != asdict(cfg):
        raise ValueError("Wrong fixed-film comparison")
    study.verify(stops, reference(tool, cfg), cfg, packet["branches"])


def run(tape, tool, cfg):
    branches = study.solve(tape, reference(tool, cfg), cfg)
    packet = dict(tool=tool, config=asdict(cfg), branches=branches)
    check(packet, tape.stops, tool, cfg)
    return packet


def collect(folder, archive, wall):
    # Keep the wall digest to identify the paired series. The fixed
    # coefficients never depend on observations, temperatures or ranks.
    profile = study.identify(wall, archive)
    records = study.archive_map(archive)
    rows = []
    for tool in study.TOOLS:
        key = (tool, 3, 2)
        tape = Tape.load(folder / (work.label(*key) + ".npz"))
        if study.digest(work.check(tape, key)) != study.digest(records[key]):
            raise ValueError("Different mechanical source")
        for name, cfg in design():
            if name == tool:
                rows.append(run(tape, tool, cfg))
                print("done", tool, cfg.bath, flush=True)
    return dict(profile=profile, rows=rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("wall", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = collect(
        a.folder, json.loads(a.work.read_text()), json.loads(a.wall.read_text())
    )
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
