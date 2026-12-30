"""Case-specific surface cache for both ray casting and the browser."""

import numpy as np
from scipy import ndimage as ndi

from ..spine.anatomy import HI, LO, STEP, mesh
from ..transfer.export import write_json
from ..transfer.scene import combine, part
from . import ASSETS, CASES, ROOT
from .scans import ZERO, Bone


def outside(b):
    out = []
    axes = [np.arange(n) - c for n, c in zip(b.labels.shape, ZERO)]
    for k in (22, 23, 24):
        if k != 23:
            v, f = mesh(ndi.gaussian_filter((b.labels == k).astype("f"), 0.65), axes)
        else:
            refined = [
                np.r_[np.arange(-c, low), a, np.arange(h + 1, n - c)]
                for n, c, low, h, a in zip(b.labels.shape, ZERO, LO, HI, b.axes)
            ]
            v, f = mesh(b.sample(refined), refined)
            mid = v[f].mean(1)
            outside = ((mid < LO - 1e-5) | (mid > HI + 1e-5)).any(1)
            ids, inv = np.unique(f[outside], return_inverse=True)
            v, f = v[ids], inv.reshape(-1, 3)
        out.append(part(v, f, k))
    return combine(out)


def prepare():
    records = []
    for code in CASES:
        b = Bone(code)
        v, f, n, k = outside(b)
        np.savez(ASSETS / (code + "_outer.npz"), v=v, f=f, n=n, k=k)
        b.meta["flag"] = {
            "015": "고휘도 간섭 및 줄무늬",
            "034": "좌우 3 mm · 얇은 골면",
            "031": "골면 경계 불규칙",
        }.get(code, "")
        records.append(b.meta)
        print(code, len(v), len(f), b.meta["sampled_thickness_mm"], flush=True)
    write_json(ROOT / "scans.json", records)


class SurfaceCache:
    def __init__(self, b):
        self.b = b
        with np.load(b.assets / (b.meta["case"] + "_outer.npz")) as data:
            self.fixed = tuple(data[k] for k in ("v", "f", "n", "k"))

    def compose(self, w, surface_filter=None):
        if w.mesh_count != len(w.stock.removed):
            v, f = mesh(w.stock.field, self.b.axes)
            grid = (v[f].mean(1) - LO) / STEP
            base = np.clip(np.floor(grid).astype(int), 0, np.array(w.stock.field.shape) - 2)
            changed = w.stock.field != self.b.initial
            cut = np.zeros(len(f), bool)
            for offset in np.ndindex(2, 2, 2):
                cut |= changed[tuple((base + offset).T)]
            if surface_filter is not None:
                v = surface_filter(v, f, cut)
            w.patch = part(v, f, np.where(cut, 25, 23))
            w.mesh_count = len(w.stock.removed)
        return combine([self.fixed, w.patch, *w.tissue.meshes(), *w.tool_mesh()])


if __name__ == "__main__":
    prepare()
