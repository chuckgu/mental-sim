"""Independent case IDs from the same pinned public training collection."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..atlas.fetch import get
from ..atlas.geometry import outside
from ..atlas.network import Network
from ..atlas.scans import Bone, build
from ..transfer.export import write_json
from . import ASSETS, BASE, DEVELOPMENT, HELD_OUT, ROOT


def bone(code):
    if code in DEVELOPMENT:
        return Bone(code)
    return Bone(code, assets=ASSETS, cases=HELD_OUT)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    pins = json.loads((ASSETS / "verSe.json").read_text())
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda key: get(key, manifest=pins, dest=ASSETS), pins))
    scans = json.loads((BASE / "runs/v9/scans.json").read_text())
    for code in HELD_OUT:
        build(code, assets=ASSETS, manifest=pins, resolve=lambda name: ASSETS / name)
        b = bone(code)
        if b.meta["clipped"]:
            raise RuntimeError(b.meta)
        Network(b)
        v, f, n, k = outside(b)
        np.savez(ASSETS / (code + "_outer.npz"), v=v, f=f, n=n, k=k)
        scans.append(b.meta)
        print(code, b.meta["sampled_thickness_mm"], b.limit, b.meta["anchor_rsp_mm"], flush=True)
    for item in scans:
        item["split"] = "development" if item["case"] in DEVELOPMENT else "held_out"
    write_json(ROOT / "scans.json", scans)


if __name__ == "__main__":
    main()
