"""Local access of the ball and shaft. Process public labels locally only.

Keep the measured origin and projected ridge even when the shaft is tilted.
A positive result for the medial proxy or L3 means possible interference,
not a segmented spinous process or an adjudicated surgical collision.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from drillbench.studio.current import SHAFT
from drillbench.studio.lamina import RADIUS
from drillbench.studio.laminar_window import (
    _image,
    axis_frame,
    local_frame,
    Envelope,
)
from drillbench.studio.wedge import fit_planes
from .laminar_measure import RSP_FROM_RAS, SPLITS, load_pair
from .wedge_pose import Mount
from .wedge_study import ROOT, sites, windows

PITCH = 0.2
LIMIT = 2.0  # record gaps larger than this as a lower bound
RIDGE = "medial"
UPPER = "upper"
LOWER = "lower"
OVER = "overhang"
STRUCTURES = (RIDGE, UPPER, LOWER, OVER)
LENGTH = 40.0


def ridge(rsp, border, center):
    """Central posterior part of L4, using the fixed half-prominence line."""
    return (abs(rsp[:, 0]) <= border) & (rsp[:, 2] >= center)


def screen(cloud, centre, mount):
    """Return min surface clearance in mm, capped at LIMIT.

    Samples are in the *original* CT tool axes. Include entry from the
    posterior rim of the crop and the stem above each actual centre.
    """
    p = (cloud - mount.origin) @ mount.rotation
    start = mount.start
    lo = np.minimum(start, centre.min(0))
    hi = np.maximum(start, centre.max(0))
    keep = (p[:, 2] <= LENGTH) & (p[:, 2] >= lo[2] - RADIUS - LIMIT)
    for i in range(2):
        keep &= (p[:, i] >= lo[i] - RADIUS - LIMIT) & (
            p[:, i] <= hi[i] + RADIUS + LIMIT
        )
    p = p[keep]
    if not len(p):
        return LIMIT
    # Insertion before the first recorded 2 ms. The standing stem on this
    # line fits within the larger swept ball.
    d = p - start
    d[:, 2] = np.minimum(0.0, d[:, 2])
    insertion = float(np.min(np.linalg.norm(d, axis=1))) - RADIUS
    heads = (
        float(
            np.min(
                cKDTree(centre).query(
                    p, workers=1, distance_upper_bound=RADIUS + LIMIT
                )[0]
            )
        )
        - RADIUS
    )
    best = min(insertion, heads, LIMIT)
    if best <= -SHAFT:
        return best
    # The infinite line through a pose is only a lower bound. A point can
    # meet this shaft only when the centre is at or below its height.
    p = p[p[:, 2] >= lo[2]]
    if not len(p):
        return best
    dist, index = cKDTree(centre[:, :2]).query(p[:, :2], workers=1)
    possible = dist < best + SHAFT
    direct = possible & (centre[index, 2] <= p[:, 2])
    if direct.any():
        best = min(best, float(dist[direct].min() - SHAFT))
    remaining = np.flatnonzero(possible & ~direct)
    for j in remaining[np.argsort(dist[remaining])]:
        if dist[j] >= best + SHAFT:
            break
        dx = centre[centre[:, 2] <= p[j, 2], :2] - p[j, :2]
        if len(dx):
            best = min(best, float(np.sqrt(np.min(np.sum(dx**2, axis=1))) - SHAFT))
    return best


def _edge(mask):
    return mask & ~ndi.binary_erosion(mask)


def chord(field, z, mid):
    """Intersect the solid interval containing the intended mid-depth.

    Rotating about the opening can bring a detached portion of the same
    label in front of the lamina. Do not score the intervening air as bone.
    """
    lo = np.full(mid.shape, np.nan)
    hi = lo.copy()
    ix = np.arange(len(z))
    k = np.rint((mid - z[0]) / (z[1] - z[0])).astype(int)
    mask = field >= 0.5
    left = (~mask) & (ix < k[..., None])
    right = (~mask) & (ix > k[..., None])
    start = len(z) - 1 - left[..., ::-1].argmax(axis=2)
    end = right.argmax(axis=2)
    valid = (k > 0) & (k < len(z) - 1) & (start < k) & (end > k)
    valid &= np.take_along_axis(mask, k.clip(0, len(z) - 1)[..., None], axis=2)[..., 0]
    samples = field[valid]

    def boundary(i):
        a = samples[np.arange(len(i)), i].astype(float)
        b = samples[np.arange(len(i)), i + 1].astype(float)
        return z[i] + (z[i + 1] - z[i]) * (0.5 - a) / (b - a)

    hi[valid] = boundary(end[valid] - 1)
    lo[valid] = boundary(start[valid])
    over = mask & (ix > end[..., None]) & valid[..., None]
    return hi, lo, over


def sample(labels, frame, row, mount, outer_center):
    side = -1 if row["site"].endswith("-L") else 1
    axes = axis_frame(side)
    target = np.asarray(row["center_rsp_mm"])
    base = target + axes @ np.array([0.0, 0.0, outer_center])
    origin = base + axes @ mount.origin
    orientation = axes @ mount.rotation
    # Include interpolation and smoothing padding on all sides, plus space
    # for the offset conditions. Profiles use the first continuous chord.
    low = np.array([-9.0, -10.0, -26.0])
    high = np.array([9.0, 10.0, 44.0])
    own = _image(labels, 23, frame, origin, orientation, PITCH, low, high)
    heights = low[2] + np.arange(own.shape[2]) * PITCH
    x, y = np.meshgrid(
        *(low[i] + np.arange(own.shape[i]) * PITCH for i in (0, 1)), indexing="ij"
    )
    upper, lower, *_ = mount.profile(x, y)
    top, inside, extra = chord(own, heights, 0.5 * (upper + lower))

    def points(mask):
        return np.argwhere(mask) * PITCH + low

    inside_l4 = own >= 0.5
    del own
    coords = points(inside_l4)
    inside_l4[inside_l4] = ridge(
        coords @ orientation.T + origin, row["ridge_mm"], target[2]
    )
    src = {
        RIDGE: mount.to_bone(points(_edge(inside_l4))),
        OVER: mount.to_bone(points(_edge(extra))),
    }
    for level, name in [(22, UPPER), (24, LOWER)]:
        other = _image(labels, level, frame, origin, orientation, PITCH, low, high)
        src[name] = mount.to_bone(points(_edge(other >= 0.5)))
        src[name + "_available"] = np.any(labels == level)
    return dict(**src, pitch=PITCH, top=top, base=inside)


def prepare(data, root):
    output = root / "access"
    output.mkdir(exist_ok=True, parents=True)
    entries = sites(data)
    for code in SPLITS[data["split"]]:
        local = [row for site, row in entries.items() if site.startswith(code + "-")]
        if not local:
            continue
        labels, affine, _ = load_pair(code)
        frame = local_frame(labels, 23, RSP_FROM_RAS @ affine[:3, :3])
        for row in local:
            fit = fit_planes(Envelope.unpack(row["patch"]))
            for normal, tag in [(False, "fixed"), (True, "normal")]:
                mount = Mount(fit.wedge, normal=normal)
                out = sample(labels, frame, row, mount, fit.outer_center_mm)
                path = output / (row["site"] + "-" + tag + ".npz")
                np.savez_compressed(path, **out)
                print(row["site"], tag, *(len(out[k]) for k in STRUCTURES), flush=True)
        del labels


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--split", choices=SPLITS, default="development")
    args = p.parse_args()
    prepare(windows(args.split), args.root)


if __name__ == "__main__":
    main()
