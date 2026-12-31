"""Stop the recorded cut on a 100 ms policy clock after coolant loss.

Keep the already warm bath and the full history of canal-side temperatures.
The first excursion ends the tested prefix, even if a later stop would be cooler.
"""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from drillbench.studio.drill_heat import Domain
from drillbench.studio.drill_source import Tape
from . import drill_series as study, drill_work as work

STEP = 0.002
TICKS = 50


def first(rows, threshold):
    """Times bound a tested prefix of decisions, not a continuous safe interval."""
    previous = None
    for item in rows:
        t = item["delay_s"]
        if item["canal_c"] > threshold:
            when = "before_loss" if t == 0 else "cutting"
        elif item["post_c"] > threshold:
            when = "after_stop"
        else:
            previous = t
            continue
        return dict(last_s=previous, first_s=t, when=when)
    return dict(last_s=previous, first_s=None, when="censored")


def horizon(tape):
    """Number of whole ticks strictly before the first empty column."""
    ends = np.full(tape.layers.shape, len(tape.dt), dtype=np.int64)
    gone = np.flatnonzero(tape.left < 1.0e-13)
    ticks = np.searchsorted(tape.offsets[1:], gone, side="right")
    np.minimum.at(ends.ravel(), tape.cells[gone], ticks)
    return int(ends.max(axis=2).min())


def window(tape, c, cfg, warm, gate, prior_peak, last):
    d = warm.copy()
    d.spec = replace(cfg, bath=replace(cfg.bath, flow_ml_min=0.0))
    before = d.ledger()
    peak = prior_peak
    trials = []
    limit = "breakthrough" if last < len(tape.dt) else "end_of_drive"
    for tick in range(gate, last + 1, TICKS):
        if tick != gate:
            curve = d.advance(tape, tick - TICKS, tick)
            peak = max(peak, float(curve[:, 0].max()))
        stop = d.copy()
        depth = float(stop.left.sum(axis=2).min()) / c.n
        if depth <= 0:
            raise ArithmeticError("Open column in delayed stop")
        # Every alternative is a full stop. Heat after this point comes only
        # from the specimen and trapped bulk water at that particular tick.
        dt, readings = stop.cool(study.POST, STEP)
        ledger = stop.ledger()
        study.balance(ledger, float(tape.heat[: tape.offsets[tick]].sum()), cfg)
        if ledger["effluent_j"] != before["effluent_j"]:
            raise ArithmeticError("Cooling continued through a closed outlet")
        top = int(readings[:, 0].argmax())
        trials.append(
            dict(
                delay_s=(tick - gate) // TICKS / 10,
                remaining_mm=depth,
                canal_c=peak,
                at_stop_c=float(d.t[:, :, 0].max()),
                post_c=float(readings[top, 0]),
                post_peak_s=float(dt[: top + 1].sum()),
                end_c=float(readings[-1, 0]),
                input_j=ledger["input_j"],
                effluent_j=ledger["effluent_j"],
                vapor_j=ledger["vapor_j"],
                max_error_j=max(
                    abs(ledger[k]) for k in ("water_error_j", "error_j", "bone_error_j")
                ),
            )
        )
        if max(peak, readings[top, 0]) > 47:
            limit = "exceeded_both"
            break
    return dict(
        before=before,
        loss_s=gate * STEP,
        limit=limit,
        at_43=first(trials, 43),
        at_47=first(trials, 47),
        stops=trials,
    )


def delay(tape, c, cfg):
    tape.verify()
    if not (
        c == replace(study.base(c.tool, "flow"), share=c.share)
        and cfg.bath.flow_ml_min == 150
        and cfg.bath.volume_ml == 2
        and cfg.other_to_water == cfg.heat_scale == 1.0
        and cfg.bone == c.share / 100
        and np.all(tape.dt == STEP)
        and tuple(s.target_mm for s in tape.stops) == study.LEVELS
    ):
        raise ValueError("Unexpected timed interruption case")
    warm = Domain.from_layers(tape.layers, 1 / c.n, cfg)
    peak = cfg.initial_c
    last = horizon(tape)
    done = 0
    out = []
    for e in tape.stops:
        gate = e.index + 1
        if e.jump or not done < gate <= last:
            raise ValueError("Cut cannot reach the trigger with bone still present")
        if done < e.index:
            peak = max(peak, float(warm.advance(tape, done, e.index)[:, 0].max()))
        peak = max(peak, float(warm.advance(tape, e.index, gate)[0, 0]))
        done = gate
        row = window(tape, c, cfg, warm, gate, peak, last)
        out.append(dict(target_mm=e.target_mm, **row))
    return out


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ("folder", "work", "film"):
        p.add_argument(arg, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    archive = json.loads(a.work.read_text())
    wall = study.read_film(a.film)
    profile = study.identify(wall, archive)
    saved = study.archive_map(archive)
    rows = []
    for tool in study.TOOLS:
        ref = study.base(tool, "flow")
        tape = Tape.load(a.folder / (work.label(*ref.stream) + ".npz"))
        if study.digest(work.check(tape, ref.stream)) != study.digest(
            saved[ref.stream]
        ):
            raise ValueError("Mismatched source")
        for share in study.SHARES:
            c = replace(ref, share=share)
            branches = delay(tape, c, study.prescribe(c, wall))
            rows.append(dict(case=asdict(c), branches=branches))
            print(c.label, [(r["at_43"], r["at_47"]) for r in branches], flush=True)
    result = dict(profile=profile, policy_s=STEP * TICKS, rows=rows)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
