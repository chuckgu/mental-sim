"""Draw why the place of the lens decides whether the first hole is seen.

One lamina of `laminotomy_sight` is cut with level layers until the falling force makes
the robot take the burr out. The groove is shown as it is then, cut open lengthwise.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from drillbench.studio.lamina import TOP
from drillbench.studio.laminotomy_four import DRAWN

from . import laminotomy_laminae as laminae
from . import laminotomy_sight as sight
from .laminotomy_policy import ALONG

SITE, BREATH_MM, AT = "034-L4-L", 1.5, 0.13
INK, MUTED, BLUE, RED = "#0b1020", "#505969", "#1c3cff", "#b42318"
BONE = "#e6e0d4"
STEP = 0.05
SCALE = 15.0
WIDE, HIGH = 1080, 650
NAMES = dict(tail="렌즈가 꼬리 쪽에 있을 때", head="렌즈가 머리 쪽에 있을 때")


class Found(Exception):
    """The robot has the burr out and looks for the first time with a hole there."""


class Level(laminae.Shaped):
    def inspect(self, patience=6.0):
        yield from super().inspect(patience)
        raise Found


def first_look(site=SITE):
    place = next(p for p in laminae.places() if p.site == site)
    bone = laminae.Bone(place, BREATH_MM, AT)
    try:
        laminae.play(bone, Level(bone, place, "level"))
    except Found:
        return place, bone
    raise ValueError("It never looked")


class Section:
    """The bone in the plane that holds the groove and both places of the lens."""

    def __init__(self, bone):
        g = bone.machine.world.grid
        self.left = g.solid * (1.0 - g.wear)
        self.h, self.sample = g.h, bone.sample
        self.origin = np.array([a[0] for a in g.axes]) - TOP
        self.last = np.array(self.left.shape) - 1

    def inner(self, s):
        x, y = np.multiply.outer(ALONG, s)
        return self.sample.heights(x, y)[1]

    def bone(self, s, z):
        """Share of bone. Outside of the specimen the two faces go on."""
        p = np.array([ALONG[0] * s, ALONG[1] * s, z]) - self.origin[:, None]
        cells = p / self.h
        inside = ((cells >= 0.0) & (cells <= self.last[:, None])).all(axis=0)
        found = map_coordinates(self.left, cells, order=1)
        return np.where(inside, found, (z < 0.0) & (z > self.inner(s)))

    def floor(self, s):
        """Height of the first bone from above, or the inner face where it is open."""
        z = np.arange(0.0, -14.0, -STEP)
        shown = np.array([self.bone(np.full(len(z), v), z) for v in s]) >= DRAWN
        top = np.where(shown.any(axis=1), z[shown.argmax(axis=1)], -np.inf)
        return np.maximum(top, self.inner(s)), ~shown.any(axis=1)

    def sight(self, lens, end):
        """From the lens to a point. Where bone stops it, or the point itself."""
        way = np.linspace(0.0, 1.0, 1500)[:-15]
        s, z = (a + way * (b - a) for a, b in zip(lens, end))
        hit = self.bone(s, z) >= DRAWN
        k = int(hit.argmax()) if hit.any() else -1
        return ((s[k], z[k]), True) if hit.any() else (end, False)


def draw(place, bone):
    cut = Section(bone)
    s = np.arange(-3.4, 3.4, STEP)
    floor, open_ = cut.floor(s)
    ends = s[open_][[0, -1]]
    hole = [(float(v), float(cut.inner(v))) for v in ends]
    world = bone.machine.world
    seen = {
        name: sight.Lens(world, bone.sample, at)(tool=False)
        for name, at in sight.LENS.items()
    }
    title = "같은 구멍도 렌즈의 자리에 따라 안 보인다"
    note = (
        f"안쪽 면이 {place.along_deg:.0f}° 기운 후궁을 수평으로 깎다가 버를 빼고 처음 "
        "들여다본 순간이다. 홈을 길이로 잘랐다."
    )
    said = ", ".join(f"{NAMES[n]} {a:.1f} mm²가 보인다" for n, a in seen.items())
    f = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDE}" height="{HIGH}" '
        f'viewBox="0 0 {WIDE} {HIGH}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{note} {said}.</desc>',
        '<style>text{font-family:"Noto Sans CJK KR","Malgun Gothic",sans-serif}'
        "</style>",
        f'<rect width="{WIDE}" height="{HIGH}" fill="#fff"/>',
    ]

    def text(x, y, words, size=16, color=MUTED, weight=400, anchor="start"):
        f.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{words}</text>'
        )

    def path(points, **style):
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        style = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in style.items())
        f.append(f'<path d="{d}" {style}/>')

    text(36, 42, title, 26, INK, 700)
    text(36, 73, note, 16)
    for k, (name, at) in enumerate(sight.LENS.items()):
        lens = float(at[:2] @ ALONG), float(at[2])
        low = 36 + 520 * k
        middle = low + (330 if name == "tail" else 158)

        def px(p, middle=middle):
            return middle + SCALE * p[0], 440 - SCALE * p[1]

        wide = [(low - middle) / SCALE, (low + 488 - middle) / SCALE]
        outer = [(wide[0], 0.0), *zip(s, floor), (wide[1], 0.0)]
        inner = [(v, float(cut.inner(v))) for v in wide[::-1]]
        path(map(px, outer + inner), fill=BONE, stroke="none")
        dura = [(v, z - laminae.DURA_MM) for v, z in inner]
        path(map(px, dura), fill="none", stroke=RED, stroke_width=1.6)
        f[-1] = f[-1].replace("/>", ' stroke-dasharray="6 5"/>')
        for end in hole:
            stop, blocked = cut.sight(lens, end)
            color = RED if blocked else BLUE
            path(map(px, (lens, stop)), fill="none", stroke=color, stroke_width=1.8)
            if blocked:
                x, y = px(stop)
                f.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{RED}"/>')
        path(map(px, hole), stroke=INK, stroke_width=5, stroke_linecap="round")
        x, y = px(lens)
        f.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{INK}"/>')
        side = 1 if name == "tail" else -1
        text(x + 18 * side, y + 6, "렌즈", 16, INK, 600, "start" if side > 0 else "end")
        text(low, 112, NAMES[name], 19, INK, 700)
        color = BLUE if seen[name] >= sight.SEE_MM2 else RED
        text(low + 488, 112, f"보이는 구멍 {seen[name]:.1f} mm²", 19, color, 700, "end")
        text(low + 8, 430, "꼬리 쪽, 두껍다", 15)
        text(low + 480, 430, "머리 쪽, 얇다", 15, anchor="end")
        x, y = px(hole[0])
        text(x - 8, y - 32, "구멍", 15, INK, 600, "end")
        text(low + 480, HIGH - 16, "경막이 있을 수 있는 높이", 15, RED, 400, "end")
    f.append("</svg>")
    return "\n".join(f) + "\n"


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.parse_args().out.write_text(draw(*first_look()))


if __name__ == "__main__":
    main()
