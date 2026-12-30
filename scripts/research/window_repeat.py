"""Compare four separate runs, excluding only the elapsed clock from equality."""

from argparse import ArgumentParser
from pathlib import Path
import json
from .suction_window_study import SCHEMA, design, audit, paired, digest

REPEAT = (
    "dura-free-3-250",
    "nerve-free-3-125",
    "ligament-free-6-125",
    "muscle-free-6-250",
)


def compare(data, other):
    if data["schema"] != SCHEMA or "repeat" in data or set(other) != set(REPEAT):
        raise ValueError("Need one original archive and four independent observations")
    rows = data["records"]
    paired(rows)
    for r, c in zip(rows, design(), strict=True):
        audit(c, r)
        if c.label in other:
            replay = other[c.label]
            audit(c, replay)
            x = dict(r, wall_s=0.0)
            y = dict(replay, wall_s=0.0)
            if digest(x) != digest(y):
                raise ValueError("Different dynamics or measurements in " + c.label)
    return dict(data, repeat=[other[k] for k in REPEAT])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    other = {k: json.loads((args.replay / (k + ".json")).read_text()) for k in REPEAT}
    data = compare(json.loads(args.archive.read_text()), other)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
