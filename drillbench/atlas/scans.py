"""Build RSP (right, superior, posterior) millimetre coordinates from NIfTI affines."""

import json

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from ..spine.anatomy import HI, LO, SHAPE, Anatomy
from ..transfer.export import write_json
from . import ASSETS, CASES, ROOT
from .fetch import MANIFEST, checksum, local

SIZE = np.array([137, 153, 161])
ZERO = np.array([68, 76, 62])
SITE = np.array([-5, -8, 35])
BASIS = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def locate(seg):
    # Same artificial fixture for all training pairs. Select a contiguous
    # posterior sheet with a clear approach, using segmentation alone.
    candidates = []
    for x in range(-15, -2):
        for y in range(-14, 6):
            ix, iy = np.array([x, y]) + ZERO[:2]
            row = seg[ix, iy]
            runs = np.flatnonzero(np.diff(np.r_[False, row == 23, False])).reshape(-1, 2) - ZERO[2]
            if not len(runs):
                continue
            bottom, end = runs[-1]
            thick = end - bottom
            if not (5 <= thick <= 22 and bottom >= 9 and 19 <= end <= 40):
                continue
            above = seg[ix - 2 : ix + 3, iy - 2 : iy + 3, end + ZERO[2] + 2 :]
            patch = seg[ix - 1 : ix + 2, iy - 1 : iy + 2, bottom + 1 + ZERO[2] : end - 1 + ZERO[2]]
            air = seg[ix - 1 : ix + 2, iy - 1 : iy + 2, bottom + ZERO[2] - 6 : bottom + ZERO[2] - 1]
            score = (
                0.08 * (x + 6) ** 2
                + 0.04 * (y + 7) ** 2
                + 0.055 * (thick - 11) ** 2
                + 9 * (1 - (patch == 23).mean())
                + 15 * (air != 0).mean()
                + 0.17 * np.count_nonzero(above)
            )
            candidates.append((float(score), x, y, int(end) - 1, int(thick)))
    if not candidates:
        raise ValueError("No usable posterior fixture")
    return min(candidates)


def build(code, *, assets=ASSETS, manifest=MANIFEST, resolve=local, reference_center=None):
    files = [resolve(f"verse{code}{suffix}.nii.gz") for suffix in ("", "_seg")]
    for f in files:
        if checksum(f) != manifest[f"VERSE20/01_training/verse{code}/{f.name}"]:
            raise ValueError("Unexpected source")
    ct, lab = [nib.load(f) for f in files]
    if ct.shape != lab.shape or not np.allclose(ct.affine, lab.affine):
        raise ValueError("CT and segmentation grids differ")
    raw = np.asarray(lab.dataobj, dtype="u1")
    return resample(
        code, assets, lab, raw, ct.get_fdata(dtype=np.float32), reference_center=reference_center
    )


def _origin(computed, reference):
    """Stabilize only the last bits of a verified public affine transform."""
    if reference is None:
        return computed
    pinned = np.asarray(reference, dtype=np.float64)
    if (
        pinned.shape != (3,)
        or not np.isfinite(pinned).all()
        or not np.allclose(computed, pinned, rtol=0, atol=1e-9)
    ):
        raise ValueError("Public L4 origin differs from the reference")
    return pinned


def resample(code, assets, lab, raw, intensity, *, reference_center=None):
    """Both verified public pairs and local input use this same fixture transform."""
    center = nib.affines.apply_affine(lab.affine, ndi.center_of_mass(raw == 23))
    center = _origin(center, reference_center)

    def sample(volume, offset, order, fill):
        to_ras = np.eye(4)
        to_ras[:3, :3] = BASIS
        to_ras[:3, 3] = center + BASIS @ (offset - ZERO)
        m = np.linalg.inv(lab.affine) @ to_ras
        return ndi.affine_transform(volume, m, output_shape=tuple(SIZE), order=order, cval=fill)

    ref = sample(raw, np.zeros(3), 0, 0)
    quality, x, y, z, thick = locate(ref)
    offset = np.array([x, y, z]) - SITE
    labels = sample(raw, offset, 0, 0)
    hu = (
        sample(intensity, offset, 1, -1024)
        .round()
        .clip(-2000, 5000)
        .astype("<i2")
    )
    to_ras = np.eye(4)
    to_ras[:3, :3] = BASIS
    to_ras[:3, 3] = center + BASIS @ offset
    if labels[tuple(SITE + ZERO)] != 23:
        raise ValueError("Fixture anchor outside L4")
    meta = dict(
        case=code,
        source_shape=lab.shape,
        spacing_mm=nib.affines.voxel_sizes(lab.affine).tolist(),
        origin_l4_ras_mm=center.tolist(),
        fixture_to_ras=to_ras.tolist(),
        source_affine=lab.affine.tolist(),
        anchor_rsp_mm=[x, y, z],
        sampled_thickness_mm=thick,
        fit_cost=round(quality, 4),
        l4_mask_mm3=int(np.sum(labels == 23)),
        clipped=[
            k
            for k in (22, 23, 24)
            if any(np.any(np.take(labels, [0, -1], axis=a) == k) for a in range(3))
        ],
    )
    np.savez_compressed(assets / (code + ".npz"), labels=labels, hu=hu, meta=json.dumps(meta))
    return meta


class Bone(Anatomy):
    def __init__(self, code, *, assets=ASSETS, cases=CASES):
        self.assets = assets
        if code not in cases:
            raise ValueError("Unknown scan")
        with np.load(assets / (code + ".npz")) as f:
            self.labels = f["labels"]
            self.hu = f["hu"]
            self.meta = json.loads(str(f["meta"]))
        self.center = ZERO
        self.axes = tuple(np.linspace(low, h, n) for low, h, n in zip(LO, HI, SHAPE))
        self.src = ndi.gaussian_filter((self.labels == 23).astype("f"), 0.65)
        self.initial = self.sample(self.axes)
        self.xyz = np.moveaxis(np.array(np.meshgrid(*self.axes, indexing="ij")), 0, -1)
        p = np.moveaxis(self.xyz + ZERO, -1, 0)
        self.intensity = ndi.map_coordinates(self.hu, p, order=1)
        x, y, z = self.xyz.transpose(3, 0, 1, 2)
        self.bottom = 35.5 - self.meta["sampled_thickness_mm"]
        self.limit = self.bottom + 1.5
        self.allowed = z >= self.limit
        self.goal = (
            ((x + 5) ** 2 + (y + 8) ** 2 <= 1.16**2)
            & (z >= self.limit + 0.5)
            & (self.initial >= 0.5)
        )
        self.meta.update(goal_cells=int(self.goal.sum()), limit_mm=self.limit)
        if not self.goal.any():
            raise ValueError("No L4 target in stock")


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    summary = []
    for code in CASES:
        build(code)
        a = Bone(code)
        print(
            code,
            a.meta["anchor_rsp_mm"],
            a.bottom,
            a.limit,
            int(a.goal.sum()),
            a.meta["clipped"],
            flush=True,
        )
        summary.append(a.meta)
    write_json(ROOT / "scans.json", summary)


if __name__ == "__main__":
    main()
