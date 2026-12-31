"""How warm the tissue under the lamina gets while a policy cuts.

The water does not push the arm, so the recorded commands alone cut the same
bone again, which the recorded tip and volume confirm. The heat of every cell
then spreads as in DRILL_HEAT.md, with two differences. The water stirs the wall
as beside a turning burr only while the burr turns below the surface. And under
the bone lies the gap of the specimen, filled with still water or with fat. Its
floor is the surface of the tissue. No heat passes it, so it gets warmer here
than tissue that takes heat up.

Temperatures of a synthetic specimen. No injury is inferred from them.
"""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.cut import Layer
from drillbench.studio.drill_heat import Bath, Domain, Spec
from drillbench.studio.drill_source import Passage, WorkMeter
from drillbench.studio.embed import GAPS
from drillbench.studio.lamina import RADIUS, TOP
from drillbench.studio.laminotomy import TASK, TURNING_RPM
from drillbench.studio.laminotomy_two import recall
from drillbench.studio.live import Motion
from drillbench.studio.thermometry import PROPERTIES, Tissue

from . import laminotomy_study as study
from .laminotomy_limits import Bare

FILLINGS = dict(water=Tissue.WATER, fat=Tissue.FAT)
SHARES = 5, 15, 30  # percent of the drilling heat that goes into the bone
FILM = Path(__file__).parents[2] / "benchmarks" / "drill-film.json"
TICK_US = 100_000
AFTER_S, STEP_S = 20.0, 0.002
MARK_C = 43.0  # a tick on the scale, see DRILL_HEAT.md
POLICIES = "careful", "force", "plan", "oracle", "no_dura"  # they cut differently


def cut(record):
    """The bone cut again with the heat of every interval. Also when it is stirred."""
    bare = Bare(recall(record["hidden"]))
    machine, w = bare.machine, bare.machine.world
    meter = WorkMeter.attach(w)
    meter.set_rpm = meter.rpm = 0.0
    g = w.grid
    block = tuple(slice(int(i.min()), int(i.max()) + 1) for i in np.nonzero(g.solid))
    layers = g.layers[block]
    if not g.solid[block].all():
        raise ValueError("Expected a whole block of bone")
    local = np.full(g.shape, -1, int)
    local[block] = np.arange(layers.size).reshape(layers.shape)
    passage = Passage(layers.shape, g.h)
    stirred = []
    for row in record["trace"][1:]:
        motion = bare.aim(Motion(**row["command"]["arm"]))(w)
        # A contact ends the record inside an interval that the arm completes.
        until = -(-round(row["time_s"] * 1.0e6) // TICK_US) * TICK_US
        while machine.elapsed_us < until:
            for r in w.intervals(next(motion)[0]):
                c = r.sample.cut
                cells, take, heat = meter.cells(c)
                cells = local.ravel()[cells]
                if r.fracture or r.sample.crush_j:  # some leave without being cut
                    gone = g.wear[block].ravel() - (1.0 - passage.remain)
                    full = np.zeros_like(gone)
                    full[cells] = heat
                    cells = np.union1d(cells, np.flatnonzero(gone > 1.0e-13))
                    take, heat = gone[cells], full[cells]
                passage.add(c.dt_s, cells, take, heat, broken=r.fracture)
                deep = w.drive.tip[2] - TOP[2] < RADIUS
                stirred.append(w.drive.rpm > TURNING_RPM and deep)
        tip = w.drive.tip - TOP
        if tip.tolist() != row["tip_mm"] or float(g.total_mm3) != row["removed_mm3"]:
            raise ArithmeticError("The commands do not cut what the record says")
    return passage.finish(layers, {}), np.array(stirred), g.h


def bed(layers, pitch, gap_mm, filling, spec):
    """Bone on the filled gap, which is never made thicker than it is."""
    n = max(1, int(gap_mm / pitch + 1.0e-6))
    outer, inner = PROPERTIES[Tissue.CORTICAL], PROPERTIES[Tissue.CANCELLOUS]
    below = PROPERTIES[FILLINGS[filling]]

    def fill(name):
        kind = np.empty(3)
        kind[Layer.CORTEX] = a = getattr(outer, name)
        kind[Layer.TRABECULAR] = b = getattr(inner, name)
        kind[Layer.TRANSITION] = 0.5 * (a + b)
        gap = np.full((*layers.shape[:2], n), getattr(below, name))
        return np.concatenate((gap, kind[layers]), axis=2)

    conductivity = fill("conductivity") * 1.0e-3
    return Domain(pitch, fill("capacity_j_mm3_k"), conductivity, spec), n


def warm(tape, stirred, pitch, gap_mm, filling, share, film):
    """Hottest place of the tissue surface during the cut and 20 s after it."""
    turning, still = (film["pooled"][k]["h50_w_m2k"] for k in ("spin", "hold"))
    bath = Bath(turning, 2.0, 150.0, after_w_m2k=still)
    spec = Spec(bath=bath, bone=0.01 * share)
    d, n = bed(tape.layers, pitch, gap_mm, filling, spec)
    deep = tape.layers.shape[2]
    cells = (tape.cells + (tape.cells // deep + 1) * n).astype(np.int32)
    turns = np.flatnonzero(np.diff(stirred)) + 1
    curve = []
    for a, b in zip((0, *turns), (*turns, len(stirred))):
        o = tape.offsets[a : b + 1]
        part = slice(o[0], o[-1])
        moved = cells[part], tape.left[part], tape.heat[part]
        y = d._apply(tape.dt[a:b], o - o[0], *moved, 1.0, stopped=not stirred[a])
        curve.append(y[:, 0])
    dt, y = d.cool(AFTER_S, STEP_S)
    q = d.ledger()
    lost = max(abs(q[k]) for k in ("error_j", "bone_error_j", "water_error_j"))
    if lost > 1.0e-6 * max(1.0e-6, q["input_j"]):
        raise ArithmeticError("Heat is not conserved")
    curve = np.concatenate((*curve, y[:, 0]))
    dt = np.concatenate((tape.dt, dt))
    return dict(
        peak_c=round(float(curve.max()), 2),
        above_43_s=round(float(dt[curve > MARK_C].sum()), 2),
    )


def episode(path):
    """One finished episode under every filling and share."""
    record = json.loads(Path(path).read_text())
    film = json.loads(FILM.read_text())
    tape, stirred, pitch = cut(record)
    below = record["hidden"]["below"]
    return dict(
        case=record["case"],
        policy=record["policy"],
        below=below,
        heat_j=round(float(tape.heat.sum()), 2),
        surface={
            f"{filling}-{share}": warm(
                tape, stirred, pitch, GAPS[below], filling, share, film
            )
            for filling in FILLINGS
            for share in SHARES
        },
    )


def markdown(rows):
    """Peak temperatures, median and range over the cases of one tissue."""
    shown = [f"{filling}-{share}" for share in SHARES for filling in FILLINGS]
    lines = ["|policy|tissue|n|" + "|".join(shown) + "|"]
    lines += ["|---|---|" + "---:|" * (len(shown) + 1)]
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"], row["below"]].append(row["surface"])
    for (policy, below), found in groups.items():
        cells = []
        for key in shown:
            x = [surface[key]["peak_c"] for surface in found]
            cells.append(f"{np.median(x):.1f} [{min(x):.1f}~{max(x):.1f}]")
        lines.append(f"|`{policy}`|{below}|{len(found)}|" + "|".join(cells) + "|")
    return "\n".join(lines)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--task", choices=study.TASKS, default=TASK)
    p.add_argument("--policy", nargs="*", choices=study.policies(), default=POLICIES)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    paths = [
        args.folder / f"{label}-{name}.json"
        for name in args.policy
        for label, _ in study.cases(args.task)
    ]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(episode, paths))
    if args.out:
        body = dict(
            task=args.task,
            film=dict(source=FILM.name, value="h50_w_m2k"),
            gap_mm=GAPS,
            after_s=AFTER_S,
            episodes=rows,
        )
        text = json.dumps(body, indent=1, allow_nan=False)
        args.out.write_text(text + "\n")
    print(markdown(rows))


if __name__ == "__main__":
    main()
