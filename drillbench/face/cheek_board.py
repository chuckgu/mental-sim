"""What the evaluation page shows of a laser episode. See `studio/evaluation.py`."""

from bisect import bisect_left, bisect_right
from functools import lru_cache

import cv2 as cv
import numpy as np

from .cheek_film import Film
from .cheek_rules import RULES, checks, measure
from .cheek_vessels import DT

QUALITY = 90
SIDE = 480  # pixels of each of the two pictures
COLD_C, HOT_C = 15.0, 75.0  # ends of the colours of the infrared picture


def limits(task):
    return {name: dict(limit=r.limit, unit=r.unit) for name, r in RULES.items()}


def _spots(hidden):
    return [(s["x_mm"], s["y_mm"], s["radius_mm"]) for s in hidden["spots"]]


def moments(rows, hidden, facts=None):
    """When each instruction began to apply and when it was broken, if it was."""
    found = checks(rows, facts, _spots(hidden))
    out = {}
    for name, state in measure(rows, facts, _spots(hidden)).items():
        rule, mine = RULES[name], [(t, v) for r, t, v in found if r == name]
        wrong = (t for t, v in mine if rule.broken(v))
        out[name] = dict(
            state,
            since_s=mine[0][0] if mine else None,
            broken_s=next(wrong, None) if state["broken"] else None,
        )
    return out


def series(rows, facts):
    """The curves at 10 Hz. A row tells how things stood when a command was over, as far
    as the skin had been looked at by then. Until then the row before it holds, and the
    start stands in front of all. At the end stands what the verdict was made from, for
    the skin was watched a little longer."""
    first = dict(time_s=0.0, hand_mm=(0.0, 0.0), note="", closed=0.0, pale=0.0)
    first |= dict(worst=0.0, coldest=0.0)
    held = [first, *rows]
    last = {k: facts[k] for k in ("worst", "coldest", "closed")}
    held.append(held[-1] | last | dict(pale=facts["closed"]))
    ends = [r["time_s"] for r in held]
    ticks = [round(DT * k, 1) for k in range(round(ends[-1] / DT) + 1)]
    at = [bisect_right(ends, t + 1e-6) - 1 for t in ticks]

    def column(digits, pick):
        return [round(float(pick(held[k])), digits) for k in at]

    hot, warm = [], None
    for k, t in zip(at, ticks):
        # Heat is measured at the start of a command, and its row comes at the end.
        if k + 1 < len(held) and "hottest_c" in held[k + 1] and ends[k] >= t - 1e-6:
            warm = held[k + 1]["hottest_c"]
        hot.append(warm)
    dose = [0.0] * len(ticks)
    for before, r in zip(held, rows):
        if r.get("given_j_cm2") is not None:
            # While it is being shot the curve stands up.
            a, b = (round(x / DT) for x in (before["time_s"], r["time_s"]))
            dose[a : b + 1] = [round(r["shot"]["j_cm2"], 2)] * (b + 1 - a)
    # A policy that has not measured the heat from the start has no such curve.
    more = {} if hot[0] is None else dict(hot_c=hot)
    # What a command is for stands beside it from its first moment.
    now = [bisect_left(ends, t - 1e-6) for t in ticks]
    return more | dict(
        time_s=ticks,
        x_mm=column(2, lambda r: r["hand_mm"][0]),
        y_mm=column(2, lambda r: r["hand_mm"][1]),
        dose_j_cm2=dose,
        pale_pct=column(1, lambda r: 100 * r["pale"]),
        closed_pct=column(1, lambda r: 100 * r["closed"]),
        worst_pct=column(1, lambda r: 100 * r["worst"]),
        frozen_pct=column(1, lambda r: 100 * r["coldest"]),
        note=[held[k]["note"] for k in now],
    )


def shots(rows, facts):
    """Every trigger pull: when, where, how much, and what had come of it when the next
    one was due."""
    out, stood, before_s = [], [], 0.0
    for r in rows:
        if r.get("shot"):
            stood.append(r["was"])
            out.append(
                dict(
                    time_s=before_s,
                    at_mm=r["at_mm"],
                    j_cm2=r["shot"]["j_cm2"],
                    held=r.get("given_j_cm2") is None,
                    cold_c=r["cold_c"],
                )
            )
        before_s = r["time_s"]
    for s, a, b in zip(out, stood, [*stood[1:], facts]):
        s |= {k: b[k] for k in ("worst", "coldest")}
        s["closed"] = round(b["closed"] - a["closed"], 4)
    return out


def episode(r):
    """What was kept and what was broken, the curves, and every shot."""
    rows, hidden, facts = r["trace"], r["hidden"], r["summary"]
    return dict(
        directives=moments(rows, hidden, facts),
        series=series(rows, facts),
        shots=shots(rows, facts),
    )


@lru_cache(maxsize=6)
def _film(path, stamp):
    return Film(path.read_bytes())


def frames(path):
    """One for every tenth of a second, and the start."""
    if not path.is_file():
        return 0
    return 1 + round(_film(path, path.stat().st_mtime_ns).head["result"]["time_s"] / DT)


def _large(image, smooth):
    way = cv.INTER_CUBIC if smooth else cv.INTER_NEAREST
    return cv.resize(image, (SIDE, SIDE), interpolation=way)


@lru_cache(maxsize=600)
def _picture(path, stamp, sight, heat):
    film = _film(path, stamp)
    both = np.zeros((SIDE, 2 * SIDE, 3), np.uint8)
    if sight >= 0:
        # Three lamps, 460, 550 and 630 nm, are blue, green and red.
        seen = film.arrays["sights"][sight].astype(float) / film.head["white"]
        shown = np.clip(1.25 * seen, 0, 1) ** (1 / 2.2)
        both[:, :SIDE] = _large(np.rint(255 * shown).astype(np.uint8), True)
    if heat >= 0:
        h = film.head
        warm = h["low_c"] + h["step_c"] * film.arrays["heats"][heat].astype(float)
        part = np.clip((warm - COLD_C) / (HOT_C - COLD_C), 0, 1)
        grey = np.rint(255 * part).astype(np.uint8)
        both[:, SIDE:] = _large(cv.applyColorMap(grey, cv.COLORMAP_INFERNO), False)
    done, data = cv.imencode(".jpg", both, [cv.IMWRITE_JPEG_QUALITY, QUALITY])
    if not done:
        raise ValueError("No picture")
    return data.tobytes()


def picture(path, k):
    """What the policy had last seen at decision k: colour, and the heat beside it."""
    stamp = path.stat().st_mtime_ns
    head, t = _film(path, stamp).head, k * DT + 1e-6
    last = (bisect_right(head[name], t) - 1 for name in ("sights_s", "heats_s"))
    return _picture(path, stamp, *last)
