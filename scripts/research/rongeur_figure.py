"""Draw how hard the sac pushes the punch aside before the dura gets into the jaws."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .rongeur_study import ACROSS, BITTEN_MM, DURA, PRESSED, TIP, first

INK, MUTED, RULE, BLUE, RED = "#0b1020", "#505969", "#d9dde5", "#1c3cff", "#b42318"
WIDE, HIGH = 1080, 850
LEFT, GAP, TALL = 84, 60, 270  # of the four panels
PANEL = (WIDE - LEFT - 36 - GAP) / 2
TOPS = 150, 500
FROM, TO, MOST = -1.0, 3.0, 600.0  # mm beyond the midline, and mN
STOP_MN = 150.0
COLUMNS = ("low", "물을 멈추고"), ("high", "물 압력이 높은 채로")
ROWS = ((0.25, 0.5), "발판이 인대에서 떨어져 있다"), (
    (PRESSED,),
    "발판을 인대에 누른다",
)


def chosen(bodies, state, heights):
    """Slides with the band in the row of the punch that start just before it."""
    for b in bodies:
        if b["state"] == state and b["name"] != "rows":
            for r in b["runs"]:
                if r["edge"] == -0.5 and r["below"] in heights:
                    yield r["lines"]


def drawing(bodies):
    title = "물을 멈추면 경막이 물리기 전에 힘이 먼저 온다"
    note = (
        "발판 끝이 가운데를 넘어가는 동안 옆으로 밀리는 힘이다. 선 하나가 띠나 경막, "
        "인대가 다른 한 번이다."
    )
    f = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDE}" height="{HIGH}" '
        f'viewBox="0 0 {WIDE} {HIGH}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{note}</desc>',
        '<style>text{font-family:"Noto Sans CJK KR","Malgun Gothic",sans-serif}'
        "</style>",
        f'<rect width="{WIDE}" height="{HIGH}" fill="#fff"/>',
    ]

    def text(x, y, words, size=15, color=MUTED, weight=400, anchor="start"):
        f.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{words}</text>'
        )

    def path(points, color, width, more=""):
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        f.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" {more}/>'
        )

    def panel(left, top, name, lines, key, first_one):
        low = top + TALL

        def at(tip, force):
            x = left + PANEL * (tip - FROM) / (TO - FROM)
            return x, low - TALL * force / MOST

        text(left, top - 14, name, 16, INK, 700)
        for force in range(0, round(MOST) + 1, 150):
            y = at(0, force)[1]
            path([(left, y), (left + PANEL, y)], RULE, 1)
            text(left - 10, y + 5, f"{force}", 13, anchor="end")
        for tip in range(-1, 4):
            words = "가운데" if not tip else f"{tip:+d}"
            text(at(tip, 0)[0], low + 22, words, 13, anchor="middle")
        f.append(
            f'<clipPath id="{key}"><rect x="{left:.1f}" y="{top - 5}" '
            f'width="{PANEL:.1f}" height="{TALL + 10}"/></clipPath>'
            f'<g clip-path="url(#{key})">'
        )
        ends = []
        for v in lines:
            bitten = first(v, DURA, BITTEN_MM)
            points = [(a[TIP], abs(a[ACROSS])) for a in v if a[TIP] >= FROM]
            free = [p for p in points if bitten is None or p[0] <= bitten]
            path([at(*p) for p in free], BLUE, 1.6, 'opacity="0.55"')
            if bitten is not None:
                rest = [at(*p) for p in points if p[0] >= bitten]
                path(rest, RED, 1.6, 'opacity="0.55"')
                ends.append(rest[0])
        for x, y in ends:
            f.append(
                f'<circle cx="{x:.1f}" cy="{max(y, top):.1f}" r="4" fill="{RED}" '
                'stroke="#fff" stroke-width="1.5"/>'
            )
        f.append("</g>")
        y = at(0, STOP_MN)[1]
        path([(left, y), (left + PANEL, y)], INK, 1.4, 'stroke-dasharray="6 5"')
        if first_one:
            text(left + 4, y - 8, "여기서 문다 (150 mN)", 13, INK)

    text(36, 42, title, 26, INK, 700)
    text(36, 73, note, 16)
    path([(36, 98), (66, 98)], BLUE, 2)
    text(74, 103, "입 안에 경막이 없다")
    path([(232, 98), (262, 98)], RED, 2)
    text(270, 103, "지금 물면 경막이 물린다")
    for top, (heights, where) in zip(TOPS, ROWS):
        for k, (state, water) in enumerate(COLUMNS):
            lines = list(chosen(bodies, state, heights))
            name = f"{water}, {where}"
            key = f"{state}-{top}"
            panel(
                LEFT + k * (PANEL + GAP),
                top,
                name,
                lines,
                key,
                top == TOPS[0] and not k,
            )
    text(
        *((LEFT + WIDE - 36) / 2, HIGH - 26),
        "발판 끝이 경막의 가운데를 넘은 거리 mm, 세로는 옆으로 밀리는 힘 mN",
        15,
        anchor="middle",
    )
    return "\n".join([*f, "</svg>\n"])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, help="what `rongeur_study.py --out` wrote")
    p.add_argument("figure", type=Path)
    args = p.parse_args()
    bodies = json.loads(args.results.read_text())["slides"]
    args.figure.write_text(drawing(bodies))


if __name__ == "__main__":
    main()
