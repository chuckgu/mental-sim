"""Matched inlet failure during the final passes, without resetting the bath."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
from pathlib import Path
import numpy as np
from drillbench.studio.drill_heat import Domain, branch
from drillbench.studio.drill_source import Tape
from . import drill_report, drill_series as study, drill_work as work


class Interrupted(Domain):
    """Switch the replacement rate only on paths that continue past the gate."""

    gate: int

    def advance(self, tape, start, stop, part=1.0):
        if start < self.gate < stop:
            first = super().advance(tape, start, self.gate)
            more = self.advance(tape, self.gate, stop, part)
            return np.vstack((first, more))
        if start >= self.gate and self.spec.bath.flow_ml_min:
            self.spec = replace(
                self.spec, bath=replace(self.spec.bath, flow_ml_min=0.0)
            )
        return super().advance(tape, start, stop, part)


def run(tape, c, cfg, base):
    d = Interrupted.from_layers(tape.layers, 1 / c.n, cfg)
    i = tape.stops[0].index
    d.gate = i + 1
    if not (
        tape.stops[0].target_mm == 2
        and d.gate <= tape.stops[1].index
        and cfg.bath.flow_ml_min == 150
        and cfg.bath.volume_ml == 2
    ):
        raise ValueError("Unavailable inlet failure boundary")
    # Reproduce the checkpoint with the identical call boundaries and skin order.
    snapshot = d.copy()
    if i:
        snapshot.advance(tape, 0, i)
    snapshot.advance(tape, i, d.gate)
    prior = snapshot.ledger()
    study.balance(prior, float(tape.heat[: tape.offsets[d.gate]].sum()), cfg)
    rows = branch(tape, d, post_s=study.POST, cool_step_s=c.ms * 0.001)
    # The cumulative ledger includes the effluent from the flowing interval.
    study.verify(tape.stops, c, cfg, rows)
    if rows[0] != base[0]:
        raise ValueError("Flow changed before inlet failure")
    for r in rows[1:]:
        if any(r[k]["effluent_j"] != prior["effluent_j"] for k in ("stop", "end")):
            raise ValueError("Heat left through the closed port")
    return dict(
        case=asdict(c),
        cutoff_s=float(tape.dt[: d.gate].sum()),
        before=prior,
        branches=rows,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    for arg in ("work", "film", "series"):
        p.add_argument(arg, type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    archive, wall, bundle = (
        json.loads(a.work.read_text()),
        study.read_film(a.film),
        json.loads(a.series.read_text()),
    )
    data, _ = drill_report.validate(bundle, wall, archive)
    saved = study.archive_map(archive)
    rows = []
    for tool in study.TOOLS:
        ref = study.base(tool, "flow")
        tape = Tape.load(a.folder / (work.label(*ref.stream) + ".npz"))
        if study.digest(work.check(tape, ref.stream)) != study.digest(
            saved[ref.stream]
        ):
            raise ValueError("Cut differs from paired series")
        for share in study.SHARES:
            c = replace(ref, share=share)
            rows.append(run(tape, c, study.prescribe(c, wall), data[c]))
            print("done", c.label, flush=True)
    result = dict(profile=bundle["profile"], rows=rows)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
