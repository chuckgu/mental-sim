"""X-ray pictures of a patient, made from a CT. Every vertebra may have moved."""

import numpy as np
from scipy import ndimage as ndi

from . import rays
from .match import Scan

# A beam of 90 kV in four parts: share of the energy, and attenuation per mm of water
# and of bone at 1 g/cm3 (NIST tables of water and cortical bone, 40, 50, 60, 80 keV).
SHARE = 0.15, 0.30, 0.35, 0.20
WATER = 0.0268, 0.0227, 0.0206, 0.0184
BONE = 0.0666, 0.0424, 0.0315, 0.0223
TRUNK_MM = 340.0, 230.0  # width and depth of the trunk, an assumption
BEHIND_MM = 85.0  # of the middle of a vertebra lies the skin of the back
BRIGHTEST = 30.0  # where the detector ends, in times of its usual dose


def trunk(scan, trunk_mm=TRUNK_MM):
    """Middle and half axes of an oval around the spine. Where the CT shows the skin of
    the back or the belly in the midline, the oval ends there."""
    x, y, _ = np.mean([scan.centre(v) for v in scan.vertebrae], axis=0)
    step, start = scan.affine[1, 1], scan.affine[1, 3]
    line = round((x - scan.affine[0, 3]) / scan.affine[0, 0])
    inside = np.flatnonzero(scan.body[line].mean(axis=1) > 0.5)
    back, belly = None, None
    for index, edge in ((inside[0], 0), (inside[-1], scan.body.shape[1] - 1)):
        if index != edge and (start + index * step < y):
            back = start + index * step
        elif index != edge:
            belly = start + index * step
    if back is None:
        back = y - BEHIND_MM if belly is None else belly - trunk_mm[1]
    if belly is None:
        belly = back + trunk_mm[1]
    return np.array([x, (back + belly) / 2]), np.array([trunk_mm[0], belly - back]) / 2


def around(view, scan, trunk_mm=TRUNK_MM):
    """Path in mm through the part of the trunk that the CT does not show.

    Without it the field of the CT would end in the strongest edges of the picture.
    """
    column, row = np.meshgrid(np.arange(view.columns), np.arange(view.rows))
    way = column[..., None] * view.u + row[..., None] * view.v
    way += view.corner - view.source
    middle, half = trunk(scan, trunk_mm)
    s, d = (view.source[:2] - middle) / half, way[..., :2] / half
    a, b, c = (d * d).sum(-1), d @ s, s @ s - 1
    root = np.sqrt(np.clip(b * b - a * c, 0, None))
    start, end = (-b - root) / a, (-b + root) / a
    back = np.linalg.inv(scan.affine)
    s, d = (back @ [*view.source, 1.0])[:3], way @ back[:3, :3].T
    d = np.where(np.abs(d) < 1.0e-12, 1.0e-12, d)
    sides = np.stack([-s / d, (np.array(scan.hu.shape) - 1 - s) / d])
    first = np.maximum(sides.min(0).max(-1), start)
    last = np.minimum(sides.max(0).min(-1), end)
    outside = end - start - np.clip(last - first, 0, None)
    return np.linalg.norm(way, axis=-1) * outside


def exposure(
    view,
    scan,
    poses,
    seed,
    *,
    photons=200,
    scatter=1.0,
    blur_mm=0.25,
    trunk_mm=TRUNK_MM
):
    """What a detector records, as the negative logarithm of its usual dose.

    `photons` reach a pixel in the middle straight from the source, since a C-arm sets
    its light by what arrives: 200 on 0.15 mm2 are one frame of fluoroscopy at about
    45 nGy. `scatter` come on top for each of them.
    """
    draw = np.random.default_rng(seed)
    back = np.linalg.inv(scan.affine)
    rest = scan.labels == 0
    hu = np.where(scan.body, scan.hu, -1000.0)
    soft = np.where(rest, np.clip(hu, -1000, 120), 40.0)
    water = rays.Volume(1 + soft / 1000, back).pictures(view).numpy()[0]
    water = water + around(view, scan, trunk_mm)
    # Sacrum, ribs and whatever else is bright stay where the CT saw them.
    other = np.where(rest, np.clip(hu - 120, 0, None), 0.0) / 1000
    bone = rays.Volume(other, back).pictures(view).numpy()[0]
    for label, pose in poses.items():
        bone += scan.bone(label).pictures(view, pose[None], 0.7).numpy()[0]
    hit = sum(s * np.exp(-w * water - b * bone) for s, w, b in zip(SHARE, WATER, BONE))
    r, c = (slice(n // 3, n - n // 3) for n in hit.shape)
    hit = np.minimum(hit * photons / np.median(hit[r, c]), BRIGHTEST * photons)
    hit = ndi.gaussian_filter(hit, blur_mm / np.linalg.norm(view.u))
    hit = np.clip(hit + scatter * ndi.gaussian_filter(hit, 40), 0, None)
    seen = draw.poisson(hit) + draw.normal(0, 2, hit.shape)
    return -np.log(np.clip(seen, 1, None) / photons).astype(np.float32)


def waves(draw, shape, spacing, length_mm):
    """A smooth random field with a mean square of one."""
    grid = [max(4, int(n * s / length_mm) + 3) for n, s in zip(shape, spacing)]
    coarse = draw.normal(size=grid)
    field = ndi.zoom(coarse, [n / g for n, g in zip(shape, grid)], order=3)
    return field / field.std()


def second_scan(
    scan, seed, *, spacing=(0.8, 0.8, 1.25), noise_hu=25.0, drawn_mm=0.35, ends_mm=12.0
):
    """The same patient in another CT: other voxels, other noise, a shorter field and
    vertebrae that were outlined a little differently. The frame stays the same.

    Outlines of the same lumbar vertebra by two people are 0.35 mm apart (root mean
    square, Cook 2012). That the difference changes over 6 mm is an assumption.
    """
    draw = np.random.default_rng(seed)
    old = scan.spacing
    spacing = np.asarray(spacing, float)
    size = (np.array(scan.hu.shape) - 1) * old
    start = draw.uniform(0, 1, 3) * spacing + [0, 0, ends_mm]
    shape = ((size - start - [0, 0, ends_mm]) / spacing).astype(int)
    place = np.stack(
        np.meshgrid(
            *(s + a * np.arange(n) for s, a, n in zip(start, spacing, shape)),
            indexing="ij",
        )
    )
    at = place / old[:, None, None, None]
    hu = ndi.map_coordinates(scan.hu, at, order=1, mode="nearest")
    hu += draw.normal(0, noise_hu, hu.shape)
    for a in range(3):
        at[a] += drawn_mm * waves(draw, shape, spacing, 6.0) / old[a]
    labels = ndi.map_coordinates(scan.labels, at, order=0, mode="nearest")
    affine = scan.affine.copy()
    affine[:3, :3] = scan.affine[:3, :3] / old * spacing
    affine[:3, 3] = scan.affine[:3, :3] @ (start / old) + scan.affine[:3, 3]
    return Scan(hu, labels, affine)
