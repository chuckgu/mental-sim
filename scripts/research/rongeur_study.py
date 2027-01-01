"""Does the punch feel the midline band before the dura gets into the jaws?

`punch_study.py` asked where one cross-section of the sac goes. Here the punch is 3 mm
wide, the sac goes on before and behind it, and one band hangs in the middle row. The
footplate slides under the ligament as far as one bite goes, at some distance from it
or pressed against it. At every 0.1 mm this notes how hard the punch is pushed and how
much dura lies where the jaws would close.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.rongeur import HOLD_N_MM2, Band, Opening
from drillbench.studio.tube import Tube

LOW, HIGH = -15.0, (0.0, 5.0, 15.0)  # cm of water outside, less the inside
STATES = "low", "high", "low-cut", "high-cut"
EDGES = -3.0, -1.5, -0.5  # mm, the midline is at zero
PRESSED = "pressed"  # up against the ligament
PRESS_N = 0.5  # with so much force
BELOW = PRESSED, 0.0, 0.25, 0.5, 1.0  # or so many mm below it
ROWS = 0.0, 3.0, 6.0  # mm along the spine from the band
SEEDS = 1, 2
NEAR = EDGES[1:], (PRESSED, 0.25, 0.5)  # where the plane study found dura in the jaws
# Nobody has measured the band. What is changed, and from what to what.
BANDS = {
    "short": dict(long_mm=0.3),
    "shortish": dict(long_mm=0.6),
    "long": dict(long_mm=2.0),
    "soft": dict(stiff=0.1),
    "stiff": dict(stiff=10.0),
    "wide": dict(wide_mm=3.0),
    "beside": dict(x_mm=1.0),
}
SACS = {
    "small": dict(area_mm2=60.0, bed_mm=3.1),
    "large": dict(area_mm2=150.0, bed_mm=4.9),
    "near": dict(gap_mm=0.6),
    "far": dict(gap_mm=1.6),
}
HOLDS = {"yielding": 0.1, "unyielding": 1.0}  # N/mm2, of the ligament
GRIDS = {  # the same sac once more in smaller pieces, whole ones of punch and band
    "around": dict(around_mm=0.35),
    "along": dict(along_mm=1 / 3),
}
STEP_MM = 0.1
BITTEN_MM = 0.2  # of dura in the jaws, as in `punch_study.py`
LIMITS_MN = 60, 100, 150, 200  # side force at which a robot could stop
TIP, ACROSS, UP, PULL, DURA = range(5)  # columns of a line
WAYS = "free", PRESSED


def jobs():
    """Name, state, seed, what differs, rows, edges, heights."""
    for state in STATES:
        for seed in SEEDS:
            yield "base", state, seed, {}, (0.0,), EDGES, BELOW
            if state in ("low", "high"):
                yield "rows", state, seed, {}, ROWS[1:], *NEAR
    changes = {k: dict(band=v) for k, v in BANDS.items()}
    changes |= {k: dict(sac=v) for k, v in {**SACS, **GRIDS}.items()}
    changes |= {k: dict(hold=v) for k, v in HOLDS.items()}
    for state in ("low", "high"):
        for name, change in changes.items():
            yield name, state, 1, change, (0.0,), *NEAR


def rested(state, seed, sac={}, band={}, hold=HOLD_N_MM2):
    """The sac at rest under a whole ligament, before the punch comes."""
    more = dict(edge_mm=-20.0, bands=(Band(**band),), hold_n_mm2=hold)
    s = Opening(Tube(**sac), seed, **more).settle(LOW)
    for head in HIGH if state.startswith("high") else ():
        s.settle(head)
    if state.endswith("cut"):
        s.strings = []
        s.settle(s.head_cm)
    return s


def slide(rest, row, edge, below):
    """The footplate goes in under an edge here. One line for every 0.1 mm, and how many
    of them were noted while the sac was not at rest. This band never breaks. Where it
    draws the dura into the metal the sac may hover, and the punch goes on, as in the
    task."""
    s = deepcopy(rest)
    s.cut[:] = edge
    s.enter(row, 0.0 if below == PRESSED else below)
    top = s.at[2]
    if below == PRESSED:  # under the edge first, then up
        s.move(edge + s.punch.rim_mm, top)
        top += PRESS_N / s.hold[s.slices_of(row)].sum()
        s.move(s.at[1], top)
    lines, hovers = [], 0
    for tip in np.arange(s.at[1], s.limit(row) + STEP_MM / 2, STEP_MM):
        hovers += not all([*s.strides(tip, top)])
        across, up = 1e3 * s.load
        line = tip, across, up, 1e3 * s.pull, s.jaws().max()
        lines.append([round(float(v), d) for v, d in zip(line, (1, 1, 1, 1, 2))])
    return dict(lines=lines) | (dict(hovers=hovers) if hovers else {})


def work(job, path):
    name, state, seed, change, rows, edges, heights = job
    s = rested(state, seed, **change)
    runs = [
        dict(row=row, edge=edge, below=below, **slide(s, row, edge, below))
        for row in rows
        for edge in edges
        for below in heights
    ]
    body = dict(name=name, state=state, seed=seed, change=change, runs=runs)
    shape = dict(z=s.z, crest=s.crest, left=s.free(-3.0), right=s.free(3.0))
    body |= {k: np.round(v, 2).tolist() for k, v in shape.items()}
    path.write_text(json.dumps(body) + "\n")
    return path.stem


def first(lines, column, limit):
    """Where the tip stands when a value first passes this limit. None if never."""
    return next((v[TIP] for v in lines if abs(v[column]) > limit), None)


def way(run):
    return PRESSED if run["below"] == PRESSED else "free"


def table(bodies):
    """For each state, with the footplate free or pressed and the band in its row or
    beside it: how often does dura get into the jaws, and how far before that does the
    punch feel it?"""
    out = {}
    runs = [
        (b["state"], way(r), r["row"], r["lines"]) for b in bodies for r in b["runs"]
    ]
    for key in [(s, w, p) for p in ("in", "beside") for s in STATES for w in WAYS]:
        state, how, where = key
        mine = [
            v
            for s, w, row, v in runs
            if (s, w, "beside" if row else "in") == (state, how, where)
        ]
        if not mine:
            continue
        dura = [first(v, DURA, BITTEN_MM) for v in mine]
        cell = dict(slides=len(mine), dura=sum(d is not None for d in dura))
        cell["side_mn"] = max(abs(v[ACROSS]) for r in mine for v in r)
        cell["up_mn"] = max(abs(v[UP]) for r in mine for v in r)
        cell["pull_mn_mm"] = max(v[PULL] for r in mine for v in r)
        for limit in LIMITS_MN:
            felt = [first(v, ACROSS, limit) for v in mine]
            both = [(f, d) for f, d in zip(felt, dura) if d is not None]
            lead = [round(d - f, 1) for f, d in both if f is not None and f < d]
            cell[str(limit)] = dict(
                felt=sum(f is not None for f in felt),
                before=len(lead),
                lead_mm=min(lead, default=None),
            )
        out["/".join(key)] = cell
    return out


def spans(bodies, limit=150):
    """For each band, sac and ligament: where the force passes the limit at the latest
    and where dura comes at the earliest. None if that never happens."""
    out = {}
    for b in bodies:
        if b["name"] == "rows" or b["state"].endswith("cut"):
            continue
        for how in WAYS:
            cell = out.setdefault(f"{b['name']}/{b['state']}/{how}", dict(n=0))
            for r in b["runs"]:
                if way(r) != how or r["edge"] not in EDGES[1:]:
                    continue  # from further back the tip does not get there
                felt = first(r["lines"], ACROSS, limit)
                dura = first(r["lines"], DURA, BITTEN_MM)
                cell["n"] += 1
                for k, v, worst in (("felt", felt, max), ("dura", dura, min)):
                    seen = [x for x in (cell.get(k), v) if x is not None]
                    cell[k] = worst(seen, default=None)
                silent = dura is not None and (felt is None or felt >= dura)
                cell["silent"] = cell.get("silent", 0) + silent
    return out


def quiet(bodies, limit=150):
    """Places where the force across is below the limit, while there is a band. Was it
    above before, on the same way in? And does dura lie in the jaws?"""
    out = {}
    for b in bodies:
        if b["state"].endswith("cut"):
            continue
        for run in b["runs"]:
            most = 0.0
            for line in run["lines"]:
                most = max(most, abs(line[ACROSS]))
                if abs(line[ACROSS]) > limit:
                    continue
                key = f"{b['state']}/{'gone' if most > limit else 'never'}"
                cell = out.setdefault(key, dict(places=0, dura=0))
                cell["places"] += 1
                cell["dura"] += line[DURA] > BITTEN_MM
    return out


STATE_NAMES = {
    "low": "물을 멈춤",
    "high": "물 압력 높음",
    "low-cut": "물을 멈춤, 띠 없음",
    "high-cut": "물 압력 높음, 띠 없음",
}
WAY_NAMES = {"free": "0~1 mm 아래", PRESSED: f"{PRESS_N} N으로 누름"}
NAMES = {
    "base": "기준: 길이 1 mm, 세기 1, 폭 1 mm",
    "short": "띠 길이 0.3 mm",
    "shortish": "띠 길이 0.6 mm",
    "long": "띠 길이 2 mm",
    "soft": "띠 세기 0.1배",
    "stiff": "띠 세기 10배",
    "wide": "띠 폭 3 mm",
    "beside": "띠가 1 mm 건너편에 달림",
    "small": "경막 단면적 60 mm²",
    "large": "경막 단면적 150 mm²",
    "near": "인대까지 0.6 mm",
    "far": "인대까지 1.6 mm",
    "yielding": "인대가 0.3배로 무름",
    "unyielding": "인대가 3배로 단단함",
    "around": "검산: 둘레를 0.35 mm로 나눔",
    "along": "검산: 길이를 1/3 mm로 나눔",
}


def markdown(body):
    limit = "150"
    out = [
        "|물과 띠|발판|띠의 자리|민 횟수|경막이 들어옴|그 전에 150 mN|가장 짧게 앞선 거리|"
    ]
    out += ["|---|---|---|---:|---:|---:|---:|"]
    for key, c in body["table"].items():
        state, how, where = key.split("/")
        lead = c[limit]["lead_mm"]
        out.append(
            f"|{STATE_NAMES[state]}|{WAY_NAMES[how]}"
            f"|{'이 줄' if where == 'in' else '3~6 mm 옆'}"
            f"|{c['slides']}|{c['dura']}|{c[limit]['before'] if c['dura'] else '—'}"
            f"|{'—' if lead is None else f'{lead:.1f} mm'}|"
        )

    def span(c):
        felt, dura = (
            "없음" if c[k] is None else f"{c[k]:.1f}" for k in ("felt", "dura")
        )
        return f"{felt} → {dura}" + (
            f" ({c['silent']}/{c['n']})" if c["silent"] else ""
        )

    out += ["", "|띠, 경막, 인대|멈춤|멈추고 누름|높음|높은 채로 누름|"]
    out += ["|---|---:|---:|---:|---:|"]
    for name, words in NAMES.items():
        cells = [body["spans"][f"{name}/{s}/{w}"] for s in STATES[:2] for w in WAYS]
        out.append(f"|{words}|{'|'.join(map(span, cells))}|")
    out += [
        "",
        "|물|그 자리까지의 옆힘|자리|경막이 입 안에 있음|",
        "|---|---|---:|---:|",
    ]
    for state in STATES[:2]:
        for key, words in (("never", "온 적 없음"), ("gone", "왔다가 사라짐")):
            c = body["quiet"].get(f"{state}/{key}", dict(places=0, dura=0))
            out.append(f"|{STATE_NAMES[state]}|{words}|{c['places']}|{c['dura']}|")
    return "\n".join(out)


def facts(bodies):
    """What the slides say. Those on a finer grid count only for themselves."""
    once = [b for b in bodies if b["name"] not in GRIDS]
    runs = [r for b in bodies for r in b["runs"]]
    hovers = [sum(len(r["lines"]) for r in runs), sum(r.get("hovers", 0) for r in runs)]
    found = dict(table=table(once), spans=spans(bodies), quiet=quiet(once))
    return found | dict(places_and_hovers=hovers)


def read(folder):
    paths = [folder / f"{j[0]}-{j[1]}-{j[2]}.json" for j in jobs()]
    bodies = [json.loads(p.read_text()) for p in paths]
    return facts(bodies) | dict(slides=bodies)


def write(body, path):
    """One slide per line, so that changes can be read."""
    rows = [json.dumps(b, ensure_ascii=False) for b in body["slides"]]
    head = {k: v for k, v in body.items() if k != "slides"}
    text = json.dumps(head, ensure_ascii=False, indent=1)[:-2]
    path.write_text(text + ',\n "slides": [\n' + ",\n".join(rows) + "\n]}\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, help="write the results here")
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    todo = [(j, args.folder / f"{j[0]}-{j[1]}-{j[2]}.json") for j in jobs()]
    todo = [(j, path) for j, path in todo if not path.exists()]
    spawn = get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=spawn) as pool:
        for job in as_completed([pool.submit(work, *a) for a in todo]):
            print(job.result(), flush=True)
    body = read(args.folder)
    print(markdown(body))
    if args.out:
        write(body, args.out)


if __name__ == "__main__":
    main()
