"""One local SVG and the six validation series, with no frames or actions."""

import json
import math
from xml.etree.ElementTree import Element, SubElement, tostring

from . import records


def figure(data):
    """Side-by-side cohorts share the same y scale. Empty tails stay empty."""
    root = Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 990 334", role="img"
    )
    title = "Practice command and report error"
    SubElement(root, "title").text = title
    SubElement(root, "desc").text = (
        "Lower is better. Each panel compares current inputs with observation history "
        "at the same demonstration count. Rings mark the chosen checkpoints."
    )
    SubElement(root, "rect", width="990", height="334", fill="white")
    g = SubElement(
        root,
        "g",
        {"font-family": "system-ui,sans-serif", "font-size": "14", "fill": "#192e40"},
    )

    def text(x, y, words, anchor="start", bold=False):
        SubElement(
            g,
            "text",
            {
                "x": str(x),
                "y": str(y),
                "text-anchor": anchor,
                "font-weight": "650" if bold else "400",
            },
        ).text = words

    def line(x1, y1, x2, y2, color, width="1", dash="none"):
        SubElement(
            g,
            "line",
            {
                "x1": str(x1),
                "x2": str(x2),
                "y1": str(y1),
                "y2": str(y2),
                "stroke": color,
                "stroke-width": width,
                "stroke-dasharray": dash,
            },
        )

    text(22, 28, title + "  ·  lower is better", bold=True)
    palette = (("#77529a", "6 4"), ("#007868", "none"))
    for (color, dash), what, x in zip(
        palette, ("Current", "With history"), (500, 625), strict=True
    ):
        line(x, 23, x + 30, 23, color, "3", dash)
        text(x + 37, 28, what)
    SubElement(g, "circle", cx="799", cy="23", r="5", fill="white", stroke="#192e40")
    text(812, 28, "Selected update")
    high = max(row["score"] for result in data.values() for row in result["checks"])
    ymax = max(1, math.ceil(high / 0.2)) * 0.2
    for panel, n in enumerate((25, 50, 100)):
        left = 60 + panel * 311
        text(left + 132, 66, f"{n} demonstrations", "middle", True)
        for i in range(5):
            y = 260 - 44 * i
            line(left, y, left + 264, y, "#cdd7df")
            if panel == 0:
                text(left - 10, y + 5, f"{i * ymax / 4:.2f}", "end")
        for step in (10, 40, 70, 100):
            text(left + 264 * (step - 10) / 90, 282, f"{step}k", "middle")
        for (color, dash), prefix in zip(
            palette, ("act-", "act-history-"), strict=True
        ):
            name = f"{prefix}{n:03d}"
            series = data[name]
            pts = {
                row["step"]: (
                    left + 264 * (row["step"] - 10000) / 90000,
                    260 - 176 * row["score"] / ymax,
                )
                for row in series["checks"]
            }
            SubElement(
                g,
                "polyline",
                {
                    "id": name,
                    "points": " ".join(f"{x:.2f},{y:.2f}" for x, y in pts.values()),
                    "fill": "none",
                    "stroke": color,
                    "stroke-width": "2.6",
                    "stroke-dasharray": dash,
                },
            )
            for step, (x, y) in pts.items():
                if step == series["best_step"]:
                    SubElement(
                        g,
                        "circle",
                        id=name + "-selected",
                        cx=str(x),
                        cy=str(y),
                        r="7" if prefix == "act-" else "5",
                        fill="white",
                        stroke=color,
                        **{"stroke-width": "2"},
                    )
                else:
                    SubElement(g, "circle", cx=str(x), cy=str(y), r="2.5", fill=color)
    text(
        495,
        315,
        "Optimizer updates  ·  checked every 10,000 on the same 10 recorded cases",
        "middle",
    )
    return tostring(root, encoding="unicode")


def write(folder, training):
    data = {
        name: dict(
            best_step=result["best_step"],
            checks=[
                {k: r[k] for k in ("step", "score", "motion_error", "matched")}
                for r in result["checks"]
            ],
        )
        for name, result in training.items()
    }
    for name, body in (
        ("curve.json", json.dumps(data, indent=2, allow_nan=False)),
        ("curve.svg", figure(data)),
    ):
        with records.atomic(folder / name) as path:
            path.write_text(body + "\n")
