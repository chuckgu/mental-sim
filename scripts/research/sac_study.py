"""Where is the dura while the pressure of the water changes?

Every section starts round, with the pressure inside 15 cm higher. The water
outside is then raised to 15 cm above the inside and lowered again. Sixteen starts
for each condition, with the roots somewhere else, because a tube that falls in can
settle in several ways.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.sac import FOLD_MM, Sac, Section

HEADS = -15.0, 0.0, 5.0, 15.0, 5.0, 0.0, -15.0  # cm outside, less the inside
SEEDS = tuple(range(1, 17))
STEP = 0.25  # cm, in the search for the pressure at which the sac falls in
FALLEN = 0.75  # of the round area
FREED = "base", "area-60", "area-150"  # where the band is cut as well
SLOW, AT_ONCE = (0.0, 0.25, 0.5, 0.75, 1.0, 5.0, 15.0), (15.0,)
BASE = {}
CONDITIONS = {
    "base": BASE,
    "area-60": dict(area_mm2=60.0, bed_mm=3.1),
    "area-150": dict(area_mm2=150.0, bed_mm=4.9),
    "bed-1": dict(bed_mm=1.0),
    "bed-8": dict(bed_mm=8.0),
    "wall-0.3": dict(wall_mm=0.3),
    "gap-0.6": dict(gap_mm=0.6),
    "gap-1.6": dict(gap_mm=1.6),
    "gap-4.7": dict(gap_mm=4.7),
    "roots-12": dict(roots=12),
    "roots-28": dict(roots=28),
    "band-slack-2": dict(slack_mm=2.0),
    "band-none": dict(slack_mm=None),
    "sleeves": dict(sleeve_mm=0.0),
    "sleeves-band-none": dict(sleeve_mm=0.0, slack_mm=None),
}


def look(s):
    if s.crossed:
        raise RuntimeError("The wall cuts through itself")
    x, top = s.crest
    side = lambda d: max(s.height(x - d), s.height(x + d))  # noqa: E731
    roof = s.section.roof
    return dict(
        head_cm=s.head_cm,
        area_mm2=s.area,
        crest_x_mm=x,
        crest_gap_mm=roof - top,
        near_gap_mm=roof - side(1.5),
        side_gap_mm=roof - side(3.0),
        rise_mm=s.rise,
        caught=s.caught,
        pull_n_mm=s.pull,
    )


def trial(name, seed, fine=1.0):
    s = Sac(Section(**CONDITIONS[name], fine=fine), seed=seed).settle(HEADS[0])
    s.most_pull, rows, shapes = 0.0, [], {}
    for k, head in enumerate(HEADS):
        s.settle(head)
        rows.append(look(s))
        if k < 4 or k == 5:
            shapes[k] = [s.wall[::2].round(3).tolist(), s.cores.round(3).tolist()]
    return dict(
        condition=name,
        seed=seed,
        rows=rows,
        most_pull_n_mm=s.most_pull,
        shapes=shapes,
    )


def freed(name, seed, fine=1.0):
    """The band is cut under pressure. Then the water is let down and up again."""
    s = Sac(Section(**CONDITIONS[name], fine=fine), seed=seed)
    for head in HEADS[:4]:
        s.settle(head)
    rows = [look(s)]
    rows.append(look(s.free().settle(15.0)))
    s.settle(-15.0)
    for path in SLOW, AT_ONCE:
        other = deepcopy(s)
        for head in path:
            other.settle(head)
        rows.append(look(other))
    return dict(condition=name, seed=seed, rows=rows)


def flips(name, fine=1.0):
    """The water that makes the sac fall in, and the water at which it rises.

    It is raised slowly here, so the shape after the fall is kept as well.
    """
    s = Sac(Section(**CONDITIONS[name], fine=fine), seed=1)
    full = s.settle(-15.0).area

    def fallen(s):
        return s.area < FALLEN * full

    head = -1.0
    while not fallen(s.settle(head, enough=fallen)):
        head += STEP
    falls = head
    slow = look(s.settle(5.0))
    head = 3.0
    while fallen(s.settle(head, enough=lambda s: not fallen(s))):
        head -= STEP
    return dict(condition=name, falls_cm=falls, rises_cm=head, slow=slow)


def work(job):
    kind, name, seed, fine = job
    if kind == "flips":
        return kind, flips(name, fine)
    if kind == "freed":
        return kind, freed(name, seed, fine)
    return kind, trial(name, seed, fine)


def summary(trials):
    out = {}
    for name in CONDITIONS:
        runs = [t for t in trials if t["condition"] == name]
        if not runs:
            continue
        rows = []
        for k, head in enumerate(HEADS):
            at = [t["rows"][k] for t in runs]
            row = dict(head_cm=head, folds=sum(r["rise_mm"] >= FOLD_MM for r in at))
            row["caught"] = sum(r["caught"] > 0 for r in at)
            for key in ("crest_gap_mm", "near_gap_mm", "side_gap_mm", "area_mm2"):
                v = np.array([r[key] for r in at])
                row[key] = [float(q) for q in (np.median(v), v.min(), v.max())]
            rows.append(row)
        pull = [t["most_pull_n_mm"] for t in runs]
        out[name] = dict(runs=len(runs), rows=rows, most_pull_n_mm=max(pull))
    return out


def released(runs):
    out = {}
    for name in FREED:
        mine = [r["rows"] for r in runs if r["condition"] == name]
        if mine:
            gaps = np.array([[q["crest_gap_mm"] for q in rows] for rows in mine])
            out[name] = [
                [float(q) for q in (np.median(v), v.min(), v.max())] for v in gaps.T
            ]
    return out


NAMES = {
    "base": "기준",
    "area-60": "단면적 60 mm²",
    "area-150": "단면적 150 mm²",
    "bed-1": "배쪽이 붙은 폭 1 mm",
    "bed-8": "배쪽이 붙은 폭 8 mm",
    "wall-0.3": "벽 0.3 mm",
    "gap-0.6": "인대까지 0.6 mm",
    "gap-1.6": "인대까지 1.6 mm",
    "gap-4.7": "인대까지 4.7 mm",
    "roots-12": "신경 12가닥",
    "roots-28": "신경 28가닥",
    "band-slack-2": "띠가 2 mm 느슨함",
    "band-none": "**띠가 없음**",
    "sleeves": "양옆도 묶임",
    "sleeves-band-none": "양옆만 묶임, 띠 없음",
}


def markdown(body):
    def span(v):
        a, b, c = (max(q, 0.0) for q in v)
        return f"{a:.1f} [{b:.1f}~{c:.1f}]"

    base = body["conditions"]["base"]
    n = base["runs"]
    out = [
        "|바깥 − 안쪽 cmH₂O|가운데|1.5 mm 옆|3 mm 옆|단면적 mm²|주름이 섬|",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in base["rows"]:
        keys = "crest_gap_mm", "near_gap_mm", "side_gap_mm"
        gaps = "|".join(span(r[k]) for k in keys)
        area = f"{r['area_mm2'][0]:.0f}"
        head = f"{r['head_cm']:+.0f}" if r["head_cm"] else "0"
        out.append(f"|{head}|{gaps}|{area}|{r['folds']}/{n}|")
    out += [
        "",
        "|조건|주름이 섬|가운데|3 mm 옆|마루 밑 2 mm에 신경|꺼짐 / 부풂 cmH₂O|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    turn = {f["condition"]: f for f in body["flips"]}
    for name, c in body["conditions"].items():
        r, f = c["rows"][3], turn[name]
        out.append(
            f"|{NAMES[name]}|{r['folds']}/{n}|{span(r['crest_gap_mm'])}"
            f"|{span(r['side_gap_mm'])}|{r['caught']}/{n}"
            f"|{f['falls_cm']:+.2f} / {f['rises_cm']:+.2f}|"
        )
    out += [
        "",
        "|경막낭|매달림|띠를 끊은 직후|내렸다가 천천히 올림|내렸다가 단번에 올림|",
        "|---|---:|---:|---:|---:|",
    ]
    for name, rows in body["freed"].items():
        out.append(f"|{NAMES[name]}|{'|'.join(map(span, rows))}|")
    return "\n".join(out)


def drawing(trials):
    """The same start with and without a band, at four pressures."""
    scale, width, floor = 15.0, 220, 236
    rows = ("base", "가운데가 인대에 매달림"), ("band-none", "매달리지 않음")
    heads = "바깥이 15 cm 낮음", "같음", "바깥이 5 cm 높음", "바깥이 15 cm 높음"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {4 * width + 40} 560"'
        ' font-family="Pretendard, Noto Sans KR, sans-serif" font-size="14">',
        '<rect width="100%" height="100%" fill="#fff"/>',
    ]
    for r, (name, title) in enumerate(rows):
        run = next(t for t in trials if (t["condition"], t["seed"]) == (name, 1))
        roof = Section(**CONDITIONS[name]).roof
        y = 262 * r + 34
        out.append(f'<text x="20" y="{y - 8}" fill="#2b2f33">{title}</text>')
        for k, head in enumerate(heads):
            x0, z0 = 20 + width * (k + 0.5), y + floor - 24
            wall, roots = (
                [(f"{x0 + scale * x:.1f}", f"{z0 - scale * z:.1f}") for x, z in q]
                for q in run["shapes"][str(k)]
            )
            top = z0 - scale * roof
            out.append(
                f'<rect x="{x0 - width / 2 + 6:.0f}" y="{top - 12:.1f}" rx="2"'
                f' width="{width - 12}" height="12" fill="#e6c977"/>'
                f'<rect x="{x0 - width / 2 + 6:.0f}" y="{z0:.1f}" rx="2"'
                f' width="{width - 12}" height="6" fill="#c9cdd2"/>'
            )
            for x, z in roots:
                out.append(f'<circle cx="{x}" cy="{z}" r="9.4" fill="#a9c4b6"/>')
            points = " ".join(",".join(q) for q in wall)
            out.append(
                f'<polygon points="{points}" fill="none" stroke="#b8443e"'
                ' stroke-width="2.6" stroke-linejoin="round"/>'
            )
            if r == 0:
                x, z = wall[0]
                out.append(
                    f'<line x1="{x0}" y1="{top:.1f}" x2="{x}" y2="{z}"'
                    ' stroke="#2b2f33" stroke-width="1.4"/>'
                )
            else:
                out.append(
                    f'<text x="{x0}" y="{z0 + 26:.0f}" text-anchor="middle"'
                    f' fill="#5b6168">{head}</text>'
                )
    return "\n".join([*out, "</svg>", ""])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, help="write the numbers here")
    p.add_argument("--figure", type=Path, help="draw eight of the shapes here")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fine", type=float, default=1.0, help="nodes, over the default")
    p.add_argument("--condition", nargs="*", choices=CONDITIONS, default=[*CONDITIONS])
    p.add_argument("--seed", type=int, nargs="*", default=SEEDS)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs, done = [], []
    for name in args.condition:
        for kind, seed in [("flips", 0), *(("trial", k) for k in args.seed)]:
            jobs.append((kind, name, seed, args.fine))
        if name in FREED:
            jobs += [("freed", name, k, args.fine) for k in args.seed]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        waiting = {}
        for job in jobs:
            path = args.folder / ("-".join(map(str, job)) + ".json")
            if not path.is_file():
                waiting[pool.submit(work, job)] = path
            done.append((job[0], path))
        for future in as_completed(waiting):
            path = waiting[future]
            if future.exception():
                pool.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError(path.stem) from future.exception()
            path.write_text(json.dumps(future.result()[1], allow_nan=False) + "\n")
            print(path.stem, flush=True)
    read = [(kind, json.loads(path.read_text())) for kind, path in done]
    trials = [r for kind, r in read if kind == "trial"]
    body = dict(
        format="sac/1",
        fine=args.fine,
        heads_cm=HEADS,
        conditions=summary(trials),
        flips=[r for kind, r in read if kind == "flips"],
        freed=released([r for kind, r in read if kind == "freed"]),
    )
    if args.out:
        args.out.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
    if args.figure:
        args.figure.write_text(drawing(trials))
    print(markdown(body))


if __name__ == "__main__":
    main()
