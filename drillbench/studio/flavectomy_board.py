"""What the evaluation page shows of an l4-flavectomy episode. See `evaluation.py`."""

from functools import lru_cache

import cv2 as cv

from .flavectomy import PLAN
from .flavectomy_film import Film
from .flavectomy_rules import RULES, checks, measure
from .rongeur import Punch

QUALITY = 90


def limits(task):
    return {name: dict(limit=r.limit, unit=r.unit) for name, r in RULES.items()}


def moments(rows, hidden, task):
    """When each instruction began to apply and when it was broken, if it was."""
    found = checks(rows)
    out = {}
    for name, state in measure(rows).items():
        mine = [(time, broken) for rule, time, _, broken in found if rule == name]
        since = mine[0][0] if mine else None
        at = next((time for time, broken in mine if broken), None)
        out[name] = dict(state, since_s=since, broken_s=at)
    return out


def series(rows, hidden):
    """The curves at 10 Hz. Across counts from the real midline, up from the ligament.

    A record tells how every step ended. The start stands in front of them.
    """
    start = dict(time_s=0.0, tip_mm=PLAN.start_mm, jaws="open", command=dict(note=""))
    start |= dict(force_n=(0.0, 0.0), dura_mm=0.0, pull_n_mm=0.0)
    rows = [rows[0] | start, *rows]

    def column(digits, pick):
        return [round(float(pick(r)), digits) for r in rows]

    return dict(
        time_s=column(1, lambda r: r["time_s"]),
        tip_mm=column(2, lambda r: r["tip_mm"][0] - hidden["side_mm"]),
        up_mm=column(2, lambda r: r["tip_mm"][1] - hidden["height_mm"]),
        along_mm=column(2, lambda r: r["tip_mm"][2]),
        side_mn=column(0, lambda r: 1e3 * r["force_n"][0]),
        lift_mn=column(0, lambda r: 1e3 * r["force_n"][1]),
        dura_mm=column(2, lambda r: r["dura_mm"]),
        pull_n_mm=column(2, lambda r: r["pull_n_mm"]),
        site_cm=column(1, lambda r: r["site_cm"]),
        bands=column(0, lambda r: r["bands"]),
        jaws=[r["jaws"] for r in rows],
        note=[r["command"]["note"] for r in rows],
    )


def bites(rows):
    """Every closing of the jaws: when, how far it cut and what it took."""
    return [
        dict(
            time_s=r["time_s"],
            row_mm=round(r["tip_mm"][2]),
            cut_mm=round(r["tip_mm"][0] - Punch.rim_mm, 2),
            dura_mm=r["bite_mm"],
            seen_mm2=r["seen_mm2"],
            bands=r["bands_cut"],
        )
        for r in rows
        if "bite_mm" in r
    ]


@lru_cache(maxsize=6)
def _film(path, stamp):
    return Film(path.read_bytes())


def frames(path):
    return len(_film(path, path.stat().st_mtime_ns)) if path.is_file() else 0


@lru_cache(maxsize=3000)
def _picture(path, stamp, k):
    image = _film(path, stamp).picture(k)[:, :, ::-1]
    done, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, QUALITY])
    if not done:
        raise ValueError("No picture")
    return data.tobytes()


def picture(path, k):
    """What the endoscope showed at decision k, drawn once more from the film."""
    return _picture(path, path.stat().st_mtime_ns, k)
