"""Sensor-location comparisons on synthetic cuts. No fit or transfer to a device."""

from argparse import ArgumentParser
from dataclasses import asdict
from itertools import product
import json
import math
from pathlib import Path
import numpy as np

from drillbench.studio.drill_heat import AIR, Bath, Domain, Spec
from drillbench.studio.drill_source import Tape, drill
from drillbench.studio.sweep import Script, Sweep, path
from . import drill_series as study
from . import drill_work as work


def design(h):
    """Under the lamina until first opening, or over a single shallow traverse."""
    arms = []
    for site, tools, flows, initial in (
        ("under", study.TOOLS, (0, 3, 9), 23.0),
        ("top", ("fluted",), (0, 150), 22.0),
    ):
        for tool, q, share in product(tools, flows, study.SHARES):
            bath = Bath(h if q else AIR.surface_w_m2k, 2.0 if q else 0.0, q, initial)
            cfg = Spec(
                bath, bone=share / 100.0, other_to_water=float(q > 0), initial_c=initial
            )
            arms.append((site, tool, q, cfg))
    return arms


def endpoints(tape, tool):
    """Locate actual tick boundaries. A drive limit may delay a pass."""
    case = drill(tool)
    world = Sweep(case, h=1 / 3, dt=0.002)
    script = Script(path(case))
    first = 0
    done = 0
    for action, phase, k in script(world):
        if phase == "dwell":
            break
        for row in world.intervals(action):
            i, j = tape.offsets[done : done + 2]
            cut = row.sample.cut
            if not (
                tape.dt[done] == cut.dt_s
                and math.isclose(tape.heat[i:j].sum(), cut.heat_j, abs_tol=1e-12)
            ):
                raise ValueError("Different drive clock or heat stream")
            done += 1
            if phase == "sweep" and k == 1:
                first = done
            if world.through is not None:
                return first, done, True
    if not script.complete or not first or k != case.passes:
        raise ValueError("Incomplete mechanical path")
    return first, done, False


def cadence(dt, curve):
    """Values at the nearest controller endpoint to each elapsed 10 seconds."""
    clock = np.cumsum(dt)
    count = math.floor((clock[-1] + 1.0e-9) / 10.0)
    return [float(curve[np.argmin(abs(clock - 10 * i))]) for i in range(1, count + 1)]


def probe(d):
    # The top is z = 6 mm. z = 4 mm is between two original cell centers.
    nx, ny, nz = d.t.shape
    if nx % 2 != 1 or ny % 2 != 1 or d.pitch != 1 / 3 or nz != 18:
        raise ValueError("No center probe for this lattice")
    loc = (nx // 2, ny // 2, slice(11, 13))
    if not np.all(d.left[loc] == 1):
        raise ValueError("Cut reached temperature probe")
    return float(d.t[loc].mean())


def final(d, tape, end):
    q = d.ledger()
    study.balance(q, float(tape.heat[: tape.offsets[end]].sum()), d.spec)
    return dict(
        end_s=float(tape.dt[:end].sum()),
        residual_mm=float(d.left.sum(axis=2).min() * d.pitch),
        ledger=q,
    )


def top(tape, cfg, end):
    d = Domain.from_layers(tape.layers, 1 / 3, cfg)
    samples = d.advance(tape, 0, end)
    peak = float(samples[:, 1].max())
    return dict(
        **final(d, tape, end),
        outer_peak_c=peak,
        rise_c=peak - cfg.initial_c,
        above_camera_span=peak > 100.0,
        probe_end_c=probe(d),
    )


def underside(tape, cfg, end, opened):
    """Read immediately at each depth, then continue cutting from the unbranched state."""
    d = Domain.from_layers(tape.layers, 1 / 3, cfg)
    trace = []
    depths = []
    done = 0
    for event in tape.stops:
        i = event.index
        if not (done <= i < end) or event.jump:
            raise ValueError("Depth outside comparison window")
        if done < i:
            trace.append(d.advance(tape, done, i)[:, 0])
            done = i
        snap = d.copy()
        lower = snap.advance(tape, i, i + 1, event.fraction)[-1, 0]
        study.balance(snap.ledger(), event.heat_j, cfg)
        if not math.isclose(
            float(snap.left.sum(axis=2).min() * d.pitch), event.target_mm, abs_tol=1e-9
        ):
            raise ValueError("Wrong residual thickness")
        depths.append(
            dict(target_mm=event.target_mm, time_s=event.time_s, lower_c=float(lower))
        )
    trace.append(d.advance(tape, done, end)[:, 0])
    lower = np.concatenate(trace)
    summary = final(d, tape, end)
    if opened != (summary["residual_mm"] < 1e-8):
        raise ValueError("Drive and thermal grids disagree about breakthrough")
    return dict(
        **summary,
        opened=opened,
        depths=depths,
        lower_peak_c=float(lower.max()),
        lower_end_c=float(lower[-1]),
        every_10_s_c=cadence(tape.dt[:end], lower),
    )


def compare(folder, archive, wall):
    source = study.identify(wall, archive)
    source.pop("cooling_s")
    plan = design(wall["pooled"]["spin"]["h50_w_m2k"])
    records = study.archive_map(archive)
    rows = []
    for tool in study.TOOLS:
        key = (tool, 3, 2)
        tape = Tape.load(folder / (work.label(*key) + ".npz"))
        if study.digest(work.check(tape, key)) != study.digest(records[key]):
            raise ValueError("Different mechanical tape")
        first, last, opened = endpoints(tape, tool)
        for site, burr, q, cfg in plan:
            if burr != tool:
                continue
            result = (
                top(tape, cfg, first)
                if site == "top"
                else underside(tape, cfg, last, opened)
            )
            rows.append(dict(tool=burr, sensor=site, config=asdict(cfg), **result))
            print("done", site, burr, q, cfg.bone, flush=True)
    return dict(profile=source, rows=rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("wall", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = compare(
        a.folder, json.loads(a.work.read_text()), json.loads(a.wall.read_text())
    )
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
