"""What lies in the jaws of a punch that works its way across the midline?

The ligament is open on one side as far as an edge. The punch slides its footplate
under what is left and stops where it would close. Every start is brought to rest at
one pressure of the water, with the midline band whole or cut, and the punch then
tries every edge, held closer to the ligament or further below it.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.punch import Punch, Site
from drillbench.studio.sac import Section
from scripts.research.sac_study import SLOW

LOW, HIGH = -15.0, (0.0, 5.0, 15.0)  # cm of water outside, less the inside
STATES = "low", "high", "low-cut", "high-cut", "high-slow"
EDGES = -4.5, -3.0, -1.5, -0.5  # mm, the midline is at zero
ACROSS = EDGES[2:]  # bites that take the midline with them
BELOW = 0.0, 0.25, 0.5, 1.0  # mm from the ligament down to the footplate
USUAL = 0.5
SEEDS = tuple(range(1, 9))
BITTEN_MM = 0.2  # of dura in the jaws, two nodes
VARIANTS = {
    "base": {},
    "plate-1.3": dict(punch=dict(plate_mm=1.3)),
    "plate-2.6": dict(punch=dict(plate_mm=2.6)),
    "bite-2": dict(punch=dict(bite_mm=2.0)),
    "band-3": dict(section=dict(slack_mm=2.0)),
    "gap-4.7": dict(section=dict(gap_mm=4.7)),
    "area-60": dict(section=dict(area_mm2=60.0, bed_mm=3.1)),
    "area-150": dict(section=dict(area_mm2=150.0, bed_mm=4.9)),
}
SHARP_MN = 3 * 50 / np.sqrt(50)  # three times the noise of a mean over 0.1 s
ZERO_MN = 20.0  # by which the wrist may be off
CAMERA_DEG = 60.0  # over the horizon, as in the laminotomy task
FIELDS = (
    *("edge", "below", "dura_mm", "roots", "band", "across_mn", "up_mn"),
    *("pull_mn_mm", "seen_deg"),
)


def ready(state, seed, section):
    """The sac at rest before the punch comes, under a whole ligament."""
    s = Site(section, seed, edge_mm=-20.0).settle(LOW)
    if state.startswith("high"):
        for head in HIGH:
            s.settle(head)
    if state not in ("low", "high"):
        s.free().settle(s.head_cm)
    if state == "high-slow":
        for head in (LOW, *SLOW):
            s.settle(head)
    return s


def bite(rested, edge, below, punch):
    """One row of the table, and the section as it stands before the jaws close."""
    s = deepcopy(rested)
    s.edge_mm, s.punch = edge, punch
    before = s.wall.copy()
    s.reach(below)
    if s.crossed:
        raise RuntimeError("The wall cuts through itself")
    jaws, (across, up) = s.jaws, 1e3 * s.push
    # From how high over the horizon can the camera see that dura beforehand? It
    # looks past the lower corner of the ligament.
    x, z = before[s.bitten].T
    seen = np.degrees(np.arctan2(s.section.roof - z, np.maximum(x - edge, 1e-6)))
    row = edge, below, *jaws.values(), across, up, 1e3 * s.pull
    return [*map(float, row), float(seen.max()) if len(seen) else None], s


def pack(s):
    return dict(
        wall=s.wall[::2].round(3).tolist(),
        cores=s.cores.round(3).tolist(),
        band=s.x[2 * s.last :].reshape(-1, 2).round(3).tolist(),
        tool=s.at,
        edge=s.edge_mm,
    )


def work(job):
    variant, state, seed = job
    v = VARIANTS[variant]
    section, punch = Section(**v.get("section", {})), Punch(**v.get("punch", {}))
    rested = ready(state, seed, section)
    rows, shapes = [], [pack(rested)]
    main = variant == "base"
    for edge in EDGES if main else EDGES[1:]:
        for below in BELOW if main else (USUAL,):
            row, s = bite(rested, edge, below, punch)
            rows.append(row)
            if below == USUAL:
                shapes.append(pack(s))
    return dict(variant=variant, state=state, seed=seed, rows=rows, shapes=shapes)


def table(runs):
    """How often dura lies in the jaws, for each place and height."""
    out = {}
    for r in runs:
        for row in r["rows"]:
            q = dict(zip(FIELDS, row))
            key = f"{r['variant']}/{r['state']}/{q['edge']:g}/{q['below']:g}"
            c = out.setdefault(key, dict(n=0, bitten=0, roots=0, dura_mm=[]))
            c["n"] += 1
            c["bitten"] += q["dura_mm"] > BITTEN_MM
            c["roots"] += q["roots"] > 0
            c["dura_mm"].append(q["dura_mm"])
    for c in out.values():
        c["dura_mm"] = float(np.median(c["dura_mm"]))
    return out


def signals(runs):
    """On the bites across the midline: does the wrist feel the band on the way, and
    does the camera show beforehand the dura that ends up in the jaws?"""
    out = {}
    for state in STATES[:4]:
        rows = [
            dict(zip(FIELDS, row))
            for r in runs
            if (r["variant"], r["state"]) == ("base", state)
            for row in r["rows"]
        ]
        rows = [q for q in rows if q["edge"] in ACROSS]
        bitten = [q for q in rows if q["dura_mm"] > BITTEN_MM]
        f = np.array([abs(q["across_mn"]) for q in rows])
        out[state] = dict(
            n=len(rows),
            bitten=len(bitten),
            seen=sum(q["seen_deg"] >= CAMERA_DEG for q in bitten),
            felt=int((f > SHARP_MN + ZERO_MN).sum()),
            across_mn=[float(v) for v in np.percentile(f, [50, 0, 100])],
        )
    return out


STATE_NAMES = {
    "low": "물을 멈춤",
    "high": "물 압력 높음",
    "low-cut": "물을 멈춤, **띠를 끊음**",
    "high-cut": "물 압력 높음, **띠를 끊음**",
    "high-slow": "**끊고** 압력을 내렸다 천천히 올림",
}
VARIANT_NAMES = {
    "base": "기준",
    "plate-1.3": "발판 1.3 mm",
    "plate-2.6": "발판 2.6 mm",
    "bite-2": "한 번에 2 mm",
    "band-3": "띠 3 mm",
    "gap-4.7": "인대까지 4.7 mm, 띠 4.7 mm",
    "area-60": "단면적 60 mm²",
    "area-150": "단면적 150 mm²",
}


def markdown(body):
    cells, bite_mm = body["table"], Punch().bite_mm

    def spans(edges):
        return "|".join(f"{e:g} ~ {e + bite_mm:g}" for e in edges)

    out = [f"|상태|{spans(EDGES)}|", "|---|" + "---:|" * len(EDGES)]
    for state, name in STATE_NAMES.items():
        row = []
        for edge in EDGES:
            at = [cells[f"base/{state}/{edge:g}/{below:g}"] for below in BELOW]
            row.append(" · ".join(str(c["bitten"]) for c in at))
        out.append(f"|{name}|{'|'.join(row)}|")
    late = EDGES[1:]
    out += ["", "|조건|물|가운데까지|가운데를 넘음|가운데가 앞쪽|", "|---|---|---:|---:|---:|"]
    for variant, name in VARIANT_NAMES.items():
        for state in STATES[:2]:
            at = [cells[f"{variant}/{state}/{e:g}/{USUAL:g}"] for e in late]
            row = "|".join(f"{c['bitten']}/{c['n']} ({c['dura_mm']:.1f})" for c in at)
            out.append(f"|{name}|{'높음' if state == 'high' else '멈춤'}|{row}|")
    out += ["", "|물|띠|횟수|물림|미리 보임|힘으로 느낌|옆힘 mN|"]
    out += ["|---|---|" + "---:|" * 5]
    for state, c in body["signals"].items():
        a, b, d = c["across_mn"]
        seen = f"{c['seen']}/{c['bitten']}" if c["bitten"] else "—"
        out.append(
            f"|{'높음' if state.startswith('high') else '멈춤'}"
            f"|{'끊음' if state.endswith('cut') else '있음'}|{c['n']}|{c['bitten']}"
            f"|{seen}|{c['felt']}/{c['n']}|{a:.0f} [{b:.0f}~{d:.0f}]|"
        )
    return "\n".join(out)


@dataclass
class Panel:
    """One section of the figure. Millimetres in, SVG out."""

    x: float
    z: float
    scale: float = 13.0
    half: float = 113.0
    top: float = 208.0

    def at(self, q):
        return f"{self.x + self.scale * q[0]:.1f},{self.z - self.scale * q[1]:.1f}"

    def box(self, low, high, colour):
        x1, x2 = (
            self.x + min(max(self.scale * v, -self.half), self.half)
            for v in (low[0], high[0])
        )
        z1, z2 = (self.z - min(self.scale * v, self.top) for v in (low[1], high[1]))
        return (
            f'<rect x="{x1:.1f}" y="{z2:.1f}" width="{x2 - x1:.1f}"'
            f' height="{z1 - z2:.1f}" fill="{colour}"/>'
        )

    def line(self, points, colour, width, kind="polyline"):
        path = " ".join(map(self.at, points))
        return (
            f'<{kind} points="{path}" fill="none" stroke="{colour}"'
            f' stroke-width="{width}" stroke-linejoin="round"/>'
        )

    def dot(self, q, radius, colour):
        x, z = self.at(q).split(",")
        r = self.scale * radius
        return f'<circle cx="{x}" cy="{z}" r="{r:.1f}" fill="{colour}"/>'

    def draw(self, shape):
        p, s = Punch(), Section()
        yield self.box((shape["edge"], s.roof), (99, s.roof + 4.4), "#e6c977")
        yield self.box((-99, -0.4), (99, 0), "#c9cdd2")
        if shape["tool"]:
            tip, top = shape["tool"]
            for low, high, _ in p.boxes(tip, top):
                yield self.box(low, high, "#8f98a3")
            end = tip - p.rim_mm
            yield self.box((end - p.bite_mm, top), (end, top + 0.22), "#2f6fdb")
        for q in shape["cores"]:
            yield self.dot(q, 0.48 * s.root_mm, "#a9c4b6")
        yield self.line(shape["wall"], "#b8443e", 2.4, "polygon")
        if shape["band"]:
            chain = [(0, s.roof), *shape["band"], shape["wall"][0]]
            yield self.line(chain, "#2b2f33", 1.6)


def tight():
    """The start of the figure once more, with the footplate at the ligament."""
    s = ready("high", SEEDS[0], Section())
    return [pack(s), *(pack(bite(s, e, 0.0, Punch())[1]) for e in EDGES[1:])]


def drawing(runs):
    """One start four times: at rest, and with the punch at three places."""
    wide, high = 236, 262
    shapes = {
        run["state"]: [run["shapes"][0], *run["shapes"][2:]]
        for run in runs
        if (run["variant"], run["seed"]) == ("base", SEEDS[0])
    }
    titles = {k: name.replace("*", "") for k, name in STATE_NAMES.items()}
    away = f", 발판이 인대에서 {USUAL:g} mm 떨어짐"
    picked = (
        (titles["low"] + away, shapes["low"]),
        (titles["high"] + away, shapes["high"]),
        (titles["high"] + ", 발판을 인대에 붙임", tight()),
        (titles["high-cut"] + away, shapes["high-cut"]),
    )
    heads = "펀치를 넣기 전", "가운데까지", "가운데를 넘음", "가운데가 앞쪽"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {4 * wide + 24}'
        f' {len(picked) * high + 30}" font-family="Pretendard, Noto Sans KR,'
        ' sans-serif" font-size="14">',
        '<rect width="100%" height="100%" fill="#fff"/>',
    ]
    for r, (title, row) in enumerate(picked):
        out.append(f'<text x="12" y="{high * r + 20}" fill="#2b2f33">{title}</text>')
        for k, shape in enumerate(row):
            panel = Panel(12 + wide * (k + 0.5), high * r + 240)
            out += panel.draw(shape)
            if r == len(picked) - 1:
                out.append(
                    f'<text x="{panel.x}" y="{panel.z + 26}" text-anchor="middle"'
                    f' fill="#5b6168">{heads[k]}</text>'
                )
    return "\n".join([*out, "</svg>", ""])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, help="write the numbers here")
    p.add_argument("--figure", type=Path, help="draw some of the sections here")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = [("base", state, seed) for seed in SEEDS for state in STATES]
    jobs += [
        (variant, state, seed)
        for variant in [*VARIANTS][1:]
        for state in STATES[:2]
        for seed in SEEDS
    ]
    paths = {job: args.folder / ("_".join(map(str, job)) + ".json") for job in jobs}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        waiting = {
            pool.submit(work, job): path
            for job, path in paths.items()
            if not path.is_file()
        }
        for future in as_completed(waiting):
            path = waiting[future]
            if future.exception():
                pool.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError(path.stem) from future.exception()
            path.write_text(json.dumps(future.result(), allow_nan=False) + "\n")
            print(path.stem, flush=True)
    runs = [json.loads(path.read_text()) for path in paths.values()]
    body = dict(format="punch/1", table=table(runs), signals=signals(runs))
    if args.out:
        args.out.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
    if args.figure:
        args.figure.write_text(drawing(runs))
    print(markdown(body))


if __name__ == "__main__":
    main()
