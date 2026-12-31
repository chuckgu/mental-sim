"""Draw the mechanics, entry and force comparisons from the public archives."""

import json
import math
from pathlib import Path

from drillbench.studio.lamina import RADIUS
from drillbench.studio.laminar_window import TRAVEL_MM
from .wedge_study import ANGLES
from .wedge_cut import GAP

INK = "#0b1020"
MUTED = "#505969"
BLUE = "#1c3cff"
SEA = "#037165"
RED = "#b42318"
RULE = "#d8dfe7"
DEG = (0, *ANGLES)


def angles(records, field="peak_mm"):
    traces = {
        r["job"]["site"]: r["results"]["flat"]
        for r in records
        if r["job"]["group"] == "angle" and r["job"]["mode"] == "flat"
    }
    out = {}
    for direction in ("x", "y"):
        rows = [traces[f"inner_{direction}{d}" if d else "zero"] for d in DEG]
        if not all(r["target_s"] is not None for r in rows):
            raise ValueError("The area was not reached in every illustrated cut")
        out[direction] = [r[field] for r in rows]
    return out


def draw(records):
    values = angles(records)
    end = angles(records, "end_peak_mm")
    labels = ("홈을 가로지르는 경사", "홈을 따르는 경사")
    title = "안쪽 면의 기울기가 같아도 버가 넘어가는 깊이는 다르다"
    desc = "수평 왕복, 합성 시편. 위는 등축척 기하 예시. 아래는 8 mm²까지 측정한 최대 돌출(mm). "
    for name, axis in zip(labels, "xy"):
        desc += (
            name
            + " "
            + " · ".join(f"{d}° {p:.3f}" for d, p in zip(DEG, values[axis]))
            + ". "
        )
    desc += (
        "홈 방향에서 후퇴까지 "
        + " · ".join(f"{d}° {p:.3f}" for d, p in zip(DEG, end["y"]))
        + "."
    )
    f = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="754" viewBox="0 0 1080 754" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
        '<style>text{font-family:"Noto Sans CJK KR","Malgun Gothic",sans-serif;font-variant-numeric:tabular-nums}</style>',
        '<rect fill="#fff" width="1080" height="754"/>',
    ]

    def txt(x, y, s, size=16, color=INK, weight=400, anchor="start"):
        f.append(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, a, b, color=RULE, w=1, dash="none"):
        f.append(
            f'<line x1="{x:g}" y1="{y:g}" x2="{a:g}" y2="{b:g}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>'
        )

    def dot(x, y, r, c):
        f.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{c}"/>')

    txt(36, 42, title, 27, INK, 700)
    txt(36, 75, "마지막 층의 지령을 그대로 따른 구형 버", 17, INK, 600)
    line(585, 69, 619, 69, MUTED, 2)
    txt(629, 75, "안쪽 면", 16, MUTED)
    line(731, 69, 765, 69, RED, 2, "6 4")
    txt(775, 75, "경막을 가정한 높이 (간격 0.6 mm)", 16, RED)
    line(540, 102, 540, 380)
    s = 48
    a = math.radians(15)
    t = math.tan(a)
    d = RADIUS - 0.45
    for i, (title, c) in enumerate(zip(labels, (SEA, BLUE))):
        x = 278 + 523 * i
        y = 274
        half = 1.5 * i
        rad = RADIUS * s
        yh = y - d * s
        txt(x, 116, title + " 15°", 19, c, 700, "middle")
        left = x - 209
        right = x + 209
        top = y - 209 * t
        bottom = y + 209 * t
        f.append(
            f'<path d="M{left} 137H{right}V{top:g}L{left} {bottom:g}Z" fill="#f0f3f5"/>'
        )
        q = x + half * s
        f.append(
            f'<rect x="{x - half * s - rad:g}" y="{yh - rad:g}" width="{2 * (half * s + rad):g}" height="{2 * rad:g}" rx="{rad:g}" fill="#fff" stroke="{c}" stroke-width="2.2"/>'
        )
        line(x - half * s, yh, q, yh, c, 2)
        dot(q, yh, 4, c)
        if i:
            dot(x - half * s, yh, 4, c)
            txt(x, yh - 12, "중심 이동 3 mm", 15, c, 500, "middle")
        else:
            txt(x, yh - 12, "버 단면", 15, c, 500, "middle")
        offset = GAP * s / math.cos(a)
        line(left, bottom, right, top, MUTED, 1.8)
        line(left, bottom + offset, right, top + offset, RED, 1.8, "7 5")
        p = RADIUS - d * math.cos(a) + half * math.sin(a)
        u, v = math.sin(a), math.cos(a)
        line(q, yh, q + rad * u, yh + rad * v, c, 1.3, "4 3")
        start = s * (RADIUS - p)
        line(q + start * u, yh + start * v, q + rad * u, yh + rad * v, c, 4)
        dot(q + rad * u, yh + rad * v, 4, c)
        txt(x, 379, f"기하학적 최대 돌출   {p:.3f} mm", 17, c, 600, "middle")
    line(36, 403, 1044, 403)
    txt(36, 438, "수평 왕복의 최대 돌출 (mm)", 20, INK, 700)
    line(393, 433, 436, 433, INK, 2)
    dot(414, 433, 4.8, INK)
    txt(447, 438, "8 mm²가 열린 순간까지", 16, MUTED)
    line(665, 433, 711, 433, BLUE, 2, "5 3")
    txt(722, 438, "홈 방향 경사에서 후퇴까지", 16, BLUE)

    def xx(d):
        return 94 + 31 * d

    def yy(z):
        return 688 - 254 * (z - 0.4)

    for j in range(5):
        value = 0.4 + 0.2 * j
        y = yy(value)
        if j == 1:
            line(86, y, 889, y, RED, 1.8, "7 5")
            txt(908, y + 5, "0.6 mm", 16, RED, 600)
        else:
            line(86, y, 889, y)
        txt(69, y + 5, f"{value:.1f}", 16, RED if j == 1 else MUTED, 400, "end")
    for d in DEG:
        line(xx(d), 690, xx(d), 697, MUTED)
        txt(xx(d), 722, f"{d}°", 16, MUTED, 400, "middle")

    def polyline(series, colour, dash="none"):
        pts = " ".join(f"{xx(d):g},{yy(v):g}" for d, v in zip(DEG, series))
        f.append(
            f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2.5" stroke-dasharray="{dash}"/>'
        )

    polyline(end["y"], BLUE, "5 4")
    txt(908, yy(end["y"][-1]) + 6, "후퇴까지", 17, BLUE, 600)
    for key, name, c in [("x", "가로 경사", SEA), ("y", "홈 방향 경사", BLUE)]:
        data = values[key]
        polyline(data, c)
        for d, v in zip(DEG, data):
            dot(xx(d), yy(v), 4.8, c)
        y = yy(data[-1])
        txt(908, y + 6 if key == "y" else y + 30, name, 17, c, 600)
    f.append("</svg>")
    return "\n".join(f) + "\n"


def entry_map(records):
    """Centrelines relative to the same projected target, not simulated lesions."""
    samples = [r["outer"] for r in records if r.get("outer")]
    if not samples:
        raise ValueError("Missing optical controls")
    panels = [
        ("입구를 고정했을 때의 출구", "exit_xy_mm", "exit_in_window", BLUE),
        (
            "출구를 유지하려면 필요한 입구",
            "retarget_entry_xy_mm",
            "retarget_in_window",
            SEA,
        ),
    ]
    n = len(samples)
    counts = [sum(p[flag] for p in samples) for _, _, flag, _ in panels]
    title = "공구를 바깥면에 수직으로 세우면 축이 어디를 지나나"
    desc = f"개발 L4 {n}곳. 원래 창 안에 출구가 남는 곳은 {counts[0]}곳이다. 안쪽 중심을 유지할 경우 입구가 원래 창 안에 드는 곳은 {counts[1]}곳이다."
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 667" width="1080" height="667" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
        '<rect width="1080" height="667" fill="white"/>',
        '<style>text{font-family:"Noto Sans CJK KR","Malgun Gothic",sans-serif;font-variant-numeric:tabular-nums}</style>',
    ]

    def txt(x, y, s, size=16, color=MUTED, weight=400, anchor="middle"):
        svg.append(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    txt(36, 41, title, 26, INK, 700, "start")
    txt(
        36,
        73,
        "점 하나가 개발 L4 한 곳이다. 옅은 영역은 원래 창이고 가로축의 양수는 척추 오른쪽이다. 거리는 mm로 표시했다.",
        17,
        MUTED,
        400,
        "start",
    )
    bound = max(abs(x) for _, key, _, _ in panels for v in samples for x in v[key])
    extent = max(6, 2 * math.ceil((bound + 0.1) / 2))
    scale = 204 / extent
    cy = 365
    for side, (header, key, flag, colour) in enumerate(panels):
        cx = 286 + 515 * side
        txt(cx, 117, header, 20, INK, 600)
        txt(cx, 144, "머리 쪽", 15)
        for k in range(-extent, extent + 1, 2):
            x, y = cx + k * scale, cy - k * scale
            stroke = MUTED if k == 0 else RULE
            svg.append(
                f'<path d="M{x} {cy - 204}v408 M{cx - 204} {y}h408" fill="none" stroke="{stroke}"/>'
            )
            txt(x, cy + 226, str(k), 14)
            txt(cx - 217, y + 5, str(k), 14, anchor="end")
        rad = RADIUS * scale
        length = (TRAVEL_MM + 2 * RADIUS) * scale
        svg.append(
            f'<rect x="{cx - rad:g}" y="{cy - length / 2:g}" width="{2 * rad:g}" height="{length:g}" rx="{rad:g}" fill="{colour}" fill-opacity=".08" stroke="{colour}" stroke-width="2"/>'
        )
        for p in samples:
            x, y = p[key]
            svg.append(
                f'<circle cx="{cx + scale * x:.3f}" cy="{cy - scale * y:.3f}" r="5.7" fill="{colour}" fill-opacity=".48" stroke="{colour}"><title>({x:.2f}, {y:.2f}) mm</title></circle>'
            )
        txt(cx, cy + 251, "꼬리 쪽", 15)
        txt(cx, cy + 282, f"창 안 {counts[side]}/{n}곳", 19, colour, 700)
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def withdrawal_plot(training, evaluation):
    """Show whether low relative force locates the cuts that cross the limit."""
    title = "힘이 가장 크게 떨어진 곳과 버가 가장 깊게 지나간 곳"
    description = (
        "같은 방향으로 지나간 두 통과의 축력 비와 후퇴까지의 최대 돌출을 비교했다. "
        "0.45 미만에서 바로 빼는 규칙이 어떤 경우에 적용되는지 옅은 배경으로 표시했다."
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="530" viewBox="0 0 1080 530" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{description}</desc>',
        '<style>text{font-family:"Noto Sans CJK KR","Malgun Gothic",sans-serif;font-variant-numeric:tabular-nums}</style>',
        '<rect width="1080" height="530" fill="white"/>',
    ]

    def text(x, y, label, color=INK, size=16, weight=400, align="middle"):
        svg.append(
            f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{label}</text>'
        )

    text(36, 42, title, INK, 27, 700, "start")
    text(
        36,
        76,
        "점은 한 번 더 깎고 물러날 때까지의 최대 돌출이다. 기준선에 닿은 경우에는 판단 이후 늘어난 만큼 빨간 선으로 이었다.",
        MUTED,
        16,
        400,
        "start",
    )

    def y(mm):
        return 390 - (mm - 0.2) * 460

    for index, (data, name) in enumerate(((training, "개발"), (evaluation, "평가"))):
        left = 78 + index * 520

        def x(q):
            return left + (q - 0.28) * 700

        rows = [
            t["results"]["passes"] for t in data["traces"] if "passes" in t["results"]
        ]
        if any(r["pass_ratio"] is None for r in rows):
            raise ValueError("Unobserved force ratio in the paired study")
        limits = [r for r in rows if r["end_peak_mm"] >= GAP]
        before = sum(r["pass_ratio"] < 0.45 for r in limits)
        text(left, 119, f"{name} {len(rows)}회", INK, 21, 700, "start")
        text(
            x(0.92),
            119,
            f"도달 {len(limits)}회 중 즉시 후퇴 대상 {before}회",
            MUTED,
            16,
            400,
            "end",
        )
        svg.append(
            f'<rect x="{left}" y="145" width="{x(0.45) - left:g}" height="245" fill="{SEA}" opacity=".08"/>'
        )
        for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            col = RED if v == GAP else RULE
            svg.append(
                f'<path d="M{left} {y(v):g}H{x(0.92):g}" stroke="{col}" stroke-width="1.4"/>'
            )
            text(
                left - 10,
                y(v) + 5,
                f"{v:.1f}",
                RED if v == GAP else MUTED,
                15,
                400,
                "end",
            )
        for q in (0.3, 0.45, 0.6, 0.75, 0.9):
            col = SEA if q == 0.45 else RULE
            svg.append(
                f'<path d="M{x(q):g} 145V390" stroke="{col}" stroke-dasharray="4 4"/>'
            )
            text(x(q), 414, f"{q:.2f}", SEA if q == 0.45 else MUTED, 15)
        text(x(0.365), 166, "바로 뺄 구간", SEA, 14, 600)
        for r in sorted(rows, key=lambda a: a["end_peak_mm"]):
            q, peak = r["pass_ratio"], r["end_peak_mm"]
            crossed = peak >= GAP
            if not (0.28 <= q <= 0.92 and 0.2 <= peak <= 0.73):
                raise ValueError("Force or excursion outside plot bounds")
            if crossed:
                svg.append(
                    f'<path d="M{x(q):.3f} {y(r["decision_peak_mm"]):.3f}V{y(peak):.3f}" stroke="{RED}" stroke-width="2.5"/>'
                )
            c = RED if crossed else BLUE
            svg.append(
                f'<circle cx="{x(q):.3f}" cy="{y(peak):.3f}" r="{5.3 if crossed else 4.3}" stroke="{c}" fill="{c}" fill-opacity="{1 if crossed else 0.34}"'
                f' data-split="{data["split"]}" data-lift="{int(q < 0.45)}" data-ratio="{q:.6f}" data-peak="{peak:.6f}" data-limit="{int(crossed)}">'
                f"<title>{name} · 축력 비율 {q:.3f} · 최대 돌출 {peak:.3f} mm</title></circle>"
            )
    text(540, 454, "현재 축력 ÷ 두 층 전 같은 방향의 축력", INK, 17, 600)
    text(
        540,
        497,
        "세로축은 후퇴까지의 최대 돌출(mm)이다. 가로 기준선 0.6 mm에 닿은 경우를 빨간색으로 표시했다.",
        MUTED,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    src = json.loads(Path("benchmarks/wedge-development.json").read_text())
    Path("docs/product/research/WEDGE.svg").write_text(draw(src["traces"]))
    Path("docs/product/research/WEDGE-ENTRY.svg").write_text(entry_map(src["traces"]))
    held = json.loads(Path("benchmarks/wedge-evaluation.json").read_text())
    Path("docs/product/research/WEDGE-FORCE.svg").write_text(withdrawal_plot(src, held))
