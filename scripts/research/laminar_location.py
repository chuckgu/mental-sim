"""Development check: does reselecting the landmark move the line of approach?

Keep the vertebral frame fixed. Probe both signs of a half-voxel boundary
offset on the scout before landmark detection, then measure that shifted
surface at the newly selected site. Never use these targets for cutting.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from drillbench.studio.laminar_window import (
    RangeError,
    axial_section,
    axis_frame,
    extract,
    landmark,
    local_frame,
    scout_volume,
    uncertainty,
)
from .laminar_measure import (
    ATTRIBUTION,
    DEVELOPMENT,
    LEVELS,
    ROOT,
    RSP_FROM_RAS,
    SIDES,
    key,
    load_pair,
)


def directions():
    # The surface of an 8-interval cube projected onto a unit sphere.
    grid = np.array(
        [v for v in product(range(-4, 5), repeat=3) if max(map(abs, v)) == 4],
        dtype=float,
    )
    return grid / np.linalg.norm(grid, axis=1)[:, None]


def contours(image, basis):
    """Dilation and erosion of 0.5 mm scout by native half-voxel offsets."""
    tmp = np.empty_like(image)
    up, down = image.copy(), image.copy()
    for v in directions():
        # 0.5 native voxel divided by 0.5 mm per scout sample.
        ndi.shift(image, basis @ v, output=tmp, order=1)
        np.maximum(up, tmp, out=up)
        np.minimum(down, tmp, out=down)
    return up, down


def motion(site, new):
    change = new.origin - site.origin
    uvw = axis_frame(site.side).T @ change
    return dict(
        delta_rsp_mm=change.tolist(),
        arch_low_change_mm=new.low - site.low,
        line_shift_mm=float(np.linalg.norm(uvw[:2])),
        along_tool_mm=float(uvw[2]),
    )


def assess(code):
    if code not in DEVELOPMENT:
        raise ValueError("The re-localisation study is restricted to development cases")
    labels, affine, _ct = load_pair(code)
    records = []
    for level in LEVELS:
        frame = local_frame(labels, level, RSP_FROM_RAS @ affine[:3, :3])
        axes, image = scout_volume(labels, level, frame)

        def scout(a):
            return (*axes[:2], *axial_section(a, axes[2])[:2])

        original = scout(image)
        enlarged, reduced = contours(image, frame.axes.T @ frame.basis)
        moved = {"outward": scout(enlarged), "inward": scout(reduced)}
        for side in SIDES:
            row = dict(site=key(code, level, side))
            records.append(row)
            try:
                site = landmark(original, side)
            except RangeError as exc:
                row.update(status=str(exc))
                continue
            row.update(status="measured", center_rsp_mm=site.origin.tolist())
            for mode, view in moved.items():
                try:
                    other = landmark(view, side)
                    part = extract(labels, level, frame, other)
                    error = uncertainty(part.sheet, part.to_tool)
                    row[mode] = dict(
                        **motion(site, other),
                        at_moved_site=error[mode],
                        min_range_mm=error["min_range_mm"],
                        min_inner_span_mm=error["min_inner_span_mm"],
                    )
                except RangeError as exc:
                    row[mode] = dict(missing=str(exc))
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(assess, DEVELOPMENT) for row in group]
    nominal = json.loads(
        (
            Path(__file__).resolve().parents[2] / "benchmarks/laminar-development.json"
        ).read_text()
    )
    for a, b in zip(
        rows, (w for s in nominal["scans"] for w in s["windows"]), strict=True
    ):
        if (a["site"], a["status"]) != (b["site"], b["status"]):
            raise ValueError("Nominal scout differs from development")
        if a["status"] == "measured" and not np.allclose(
            a["center_rsp_mm"], b["center_rsp_mm"], atol=1e-5, rtol=0
        ):
            raise ValueError("Original target has moved")
    args.root.mkdir(parents=True, exist_ok=True)
    result = dict(
        format="laminar-location/1",
        source=ATTRIBUTION,
        split="development",
        directions=len(directions()),
        windows=rows,
    )
    (args.root / "location.json").write_text(
        json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    )


if __name__ == "__main__":
    main()
