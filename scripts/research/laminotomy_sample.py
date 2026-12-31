"""Copy finished episodes to benchmarks/replay, for the page of a fresh install.

    python -m scripts.research.laminotomy_sample .build/laminotomy c13.2-careful ...

The record stays as it is and has to lead to its own verdict. The pictures are
those of the episode, compressed to half the size.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZipInfo

import cv2 as cv
import numpy as np

from drillbench.studio.evaluation import SHIPPED

from . import laminotomy_report as report

QUALITY = 65


def smaller(picture):
    image = cv.imdecode(np.frombuffer(picture, np.uint8), cv.IMREAD_COLOR)
    done, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, QUALITY])
    if not done:
        raise ValueError("Not a picture")
    return data.tobytes()


def copy(folder, name, out):
    """One episode. Its film may go on, because other policies shared the way."""
    record = json.loads((folder / f"{name}.json").read_text())
    report.episode(record)
    film = record["film"]
    with ZipFile(folder / film) as old, ZipFile(out / film, "w") as new:
        for k in range(len(record["seen"])):
            page = f"{k:04d}.jpg"
            new.writestr(ZipInfo(page), smaller(old.read(page)))
    shutil.copyfile(folder / f"{name}.json", out / f"{name}.json")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("name", nargs="+", help="case and policy, such as c13.2-careful")
    p.add_argument("--out", type=Path, default=SHIPPED)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.name:
        copy(args.folder, name, args.out)


if __name__ == "__main__":
    main()
