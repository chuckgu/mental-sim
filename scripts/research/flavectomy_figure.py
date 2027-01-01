"""Draw how the dura comes into the jaws where the footplate goes in too low.

Two robots on one patient, each just before its first bite. One trusted the height in
the plan, the other had felt how high the ligament is. The films come from
`flavectomy_recount FOLDER --case x07.f2`.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from drillbench.studio.flavectomy_two_film import Film

INK, MUTED, RED = "#0b1020", "#505969", "#b42318"
LIGAMENT, STEEL, DURA = "#efd9a0", "#aab1bd", "#1c3cff"
SCALE, LEFT, RIGHT, TOP, LOW = 46, -8.4, 2.2, 2.3, -5.4  # px/mm and mm
GAP, EDGE, HEAD = 28, 36, 132  # px
CASE = "x07.f2"
ROBOTS = "no_level", "touch"
WORDS = {
    "ko": dict(
        title="인대 밑에 틈이 있으면 경막이 올라탄다",
        note="같은 환자에게 첫 입을 물기 직전의 단면이다.",
        no_level=(
            "계획한 높이로 넣었다",
            "틈 {gap:.2f} mm, 옆힘 {side:.0f} mN. 경막이 물린다.",
        ),
        touch=(
            "높이를 재고 그 높이로 넣었다",
            "틈 {gap:.2f} mm, 옆힘 {side:.0f} mN. 경막이 밀려난다.",
        ),
        ligament="황색인대",
        punch="펀치의 발판",
        jaws="물리는 자리",
        dura="경막",
    ),
    "en": dict(
        title="The dura climbs into a gap under the ligament",
        note="One patient, just before the first bite.",
        no_level=(
            "Went in at the planned height",
            "{gap:.2f} mm of gap, {side:.0f} mN across. The dura is caught.",
        ),
        touch=(
            "Measured the height first",
            "{gap:.2f} mm of gap, {side:.0f} mN across. The dura is pushed away.",
        ),
        ligament="ligament",
        punch="footplate",
        jaws="jaws",
        dura="dura",
    ),
}


def moment(trace):
    """The last look before the first bite."""
    return next(k for k, r in enumerate(trace) if r["jaws"] == "closing") - 1


def section(film, k):
    """What lies in the middle of the row of the punch, in mm from the planned midline
    and from the ligament at rest."""
    sac = film.sac(k)
    row, tip, top = sac.at
    i = int(np.argmin(np.abs(sac.z - row)))
    roof = sac.shape.roof
    return dict(
        wall=sac.wall[i, :, :2] - [0.0, roof],
        edge=sac.cut[i],
        under=sac.rise[i],
        thick=sac.thick,
        tip=tip,
        top=top - roof,
        punch=sac.punch,
    )


def drawing(cuts, language):
    """One panel for each robot, both at the same scale."""
    words = WORDS[language]
    wide, high = (RIGHT - LEFT) * SCALE, (TOP - LOW) * SCALE
    full = 2 * EDGE + 2 * wide + GAP, HEAD + high + 30
    f = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {full[0]:.0f} '
        f'{full[1]:.0f}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{words["title"]}</title>',
        f'<desc id="desc">{words["note"]}</desc>',
        '<style>text{font-family:"Noto Sans CJK KR","Malgun Gothic",sans-serif}'
        "</style>",
        f'<rect width="{full[0]:.0f}" height="{full[1]:.0f}" fill="#fff"/>',
    ]

    def text(x, y, said, size=15, color=MUTED, weight=400, anchor="start"):
        f.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{said}</text>'
        )

    def line(points, color, width, more=""):
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        f.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round" {more}/>'
        )

    text(EDGE, 42, words["title"], 26, INK, 700)
    text(EDGE, 72, words["note"], 16)
    for n, (policy, cut) in enumerate(cuts.items()):
        left = EDGE + n * (wide + GAP)

        def at(x, y):
            return left + (x - LEFT) * SCALE, HEAD + (TOP - y) * SCALE

        def box(x0, y0, x1, y1, more):
            a, b = at(x0, y1), at(x1, y0)
            f.append(
                f'<rect x="{a[0]:.1f}" y="{a[1]:.1f}" width="{b[0] - a[0]:.1f}" '
                f'height="{b[1] - a[1]:.1f}" {more}/>'
            )

        punch, tip, top, under = (cut[k] for k in ("punch", "tip", "top", "under"))
        name, what = words[policy]
        text(left, HEAD - 30, name, 17, INK, 700)
        what = what.format(gap=cut["gap"], side=cut["side"])
        text(left, HEAD - 9, what, 15, RED if policy == ROBOTS[0] else MUTED)
        f.append(
            f'<clipPath id="{policy}"><rect x="{left:.1f}" y="{HEAD}" '
            f'width="{wide:.1f}" height="{high:.1f}"/></clipPath>'
            f'<g clip-path="url(#{policy})">'
        )
        box(LEFT, LOW, RIGHT, TOP, 'fill="#f6f7f9"')
        box(cut["edge"], under, RIGHT, under + cut["thick"], f'fill="{LIGAMENT}"')
        plate = LEFT - 1, top - punch.plate_mm, tip, top
        box(*plate, f'rx="{punch.edge_mm * SCALE:.1f}" fill="{STEEL}"')
        last = tip - punch.rim_mm
        dashes = f'fill="none" stroke="{MUTED}" stroke-dasharray="5 4"'
        box(last - punch.bite_mm, top, last, TOP + 1, dashes)
        wall = np.vstack([cut["wall"], cut["wall"][:1]])
        line([at(*p) for p in wall], DURA, 3)
        # Finer than the nodes, so that the red ends where the jaws do.
        fine = np.concatenate(
            [np.linspace(a, b, 40)[:-1] for a, b in zip(wall, wall[1:])]
        )
        held = (fine[:, 0] > last - punch.bite_mm) & (fine[:, 0] < last)
        held &= fine[:, 1] > top
        for run in np.split(np.arange(len(fine)), np.flatnonzero(np.diff(held)) + 1):
            if held[run[0]] and len(run) > 1:
                line([at(*fine[i]) for i in run], RED, 4.5)
        f.append("</g>")
        text(*at(RIGHT - 2.3, 1.5), words["ligament"], 15, INK)
        text(*at(LEFT + 0.25, top - 1.1), words["punch"], 15, INK)
        text(*at(last - punch.bite_mm - 0.12, 1.85), words["jaws"], 14, anchor="end")
        text(*at(RIGHT - 1.35, -3.4), words["dura"], 15, DURA)
    return "\n".join([*f, "</svg>\n"])


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("films", type=Path, help="where `flavectomy_recount` wrote them")
    p.add_argument("figure", type=Path)
    p.add_argument("--language", choices=WORDS, default="en")
    args = p.parse_args()
    cuts = {}
    for policy in ROBOTS:
        stem = args.films / f"{CASE}-{policy}"
        trace = json.loads(stem.with_suffix(f"{stem.suffix}.json").read_text())["trace"]
        film = Film(stem.with_suffix(f"{stem.suffix}.film").read_bytes())
        row = trace[k := moment(trace)]
        cuts[policy] = section(film, k)
        cuts[policy] |= dict(gap=row["gap_mm"], side=abs(1e3 * row["force_n"][0]))
    args.figure.write_text(drawing(cuts, args.language))


if __name__ == "__main__":
    main()
