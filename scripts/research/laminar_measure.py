"""Measure paired surfaces without changing the atlas fixtures or loading any GPU code.

The command measures only the development split. The held-out split belongs to
the separate, frozen evaluation runner. Only local surface knots and scalar summaries belong in the result.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from drillbench.atlas.fetch import MANIFEST, checksum, local
from drillbench.navigation import ASSETS, DEVELOPMENT, HELD_OUT
from drillbench.studio.laminar_window import (
    Envelope,
    RangeError,
    axis_frame,
    extract,
    landmark,
    local_frame,
    metrics,
    posterior,
    uncertainty,
)

from .laminar_reference import controls

LEVELS = (22, 23, 24)
SIDES = {-1: "L", 1: "R"}
RSP_FROM_RAS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
SPLITS = {"development": DEVELOPMENT, "evaluation": HELD_OUT}
ROOT = Path(".build/laminar")
ATTRIBUTION = {
    "source": "VerSe 2020 contributors, Liebl et al. (2021), Sekuboyina et al. (2021)",
    "doi": "https://doi.org/10.1038/s41597-021-01060-0",
    "authors": "https://github.com/anjany/verse#license",
    "collection": "https://doi.org/10.1016/j.media.2021.102166",
    "license": "https://creativecommons.org/licenses/by-sa/4.0/",
    "adaptation": "Vertebral frame, local resampling, filtering, paired surface projection and geometric measurements.",
}


def key(code, level, side):
    return f"{code}-L{level - 19}-{SIDES[side]}"


def sources(code):
    if code in DEVELOPMENT:
        manifest, resolve = MANIFEST, local
    elif code in HELD_OUT:
        manifest = json.loads((ASSETS / "verSe.json").read_text())
        resolve = ASSETS.joinpath
    else:
        raise ValueError("Not a pinned public VerSe pair")
    names = [f"verse{code}{s}.nii.gz" for s in ("", "_seg")]
    return {resolve(n): manifest[f"VERSE20/01_training/verse{code}/{n}"] for n in names}


def load_pair(code):
    by_name = {}
    for path, expected in sources(code).items():
        if checksum(path) != expected:
            raise ValueError("Unexpected VerSe source digest")
        by_name[path.name] = nib.load(path)
    ct = by_name[f"verse{code}.nii.gz"]
    lab = by_name[f"verse{code}_seg.nii.gz"]
    # Same admission check as atlas.scans. Sample HU with the CT's own affine.
    if ct.shape != lab.shape or not np.allclose(ct.affine, lab.affine):
        raise ValueError("Different CT and segmentation grids or affine")
    lab = nib.as_closest_canonical(lab)
    ct = nib.as_closest_canonical(ct)
    return np.asarray(lab.dataobj, dtype="u1"), lab.affine, ct


def fingerprint(sheet):
    """Content hash independent of archive time, compression and NaN payloads."""
    h = sha256(np.array([*sheet.outer.shape, sheet.pitch], dtype="<f8").tobytes())
    for matrix in (sheet.outer, sheet.inner):
        h.update(np.where(np.isfinite(matrix), matrix, np.nan).astype("<f8").tobytes())
    return h.hexdigest()


def read_sheet(root, row):
    sites = {
        key(c, lvl, s)
        for codes in SPLITS.values()
        for c in codes
        for lvl in LEVELS
        for s in SIDES
    }
    if row["status"] != "measured" or row["site"] not in sites:
        raise ValueError("Unknown or unavailable surface")
    with np.load(root / (row["site"] + ".npz"), allow_pickle=False) as f:
        sheet = Envelope(f["outer"], f["inner"], float(f["pitch"]))
    if fingerprint(sheet) != row["surface_sha256"]:
        raise ValueError("Unexpected surface digest")
    return sheet


def ct_check(ct, affine, frame, site, sheet):
    """Contrast 1 mm to either side of the mask. Diagnostic only, never used to pick a site."""
    uv = np.stack(sheet.coordinates(), axis=-1)
    keep = sheet.window()
    to_voxel = np.linalg.solve(frame.basis, frame.axes)
    start = frame.center + to_voxel @ site.origin
    ct_from_label = np.linalg.solve(ct.affine, affine)
    shift = ct_from_label[:3, :3] @ start + ct_from_label[:3, 3]
    mat = ct_from_label[:3, :3] @ to_voxel @ axis_frame(site.side)
    out = {}
    for field, name, sign in ((sheet.inner, "inner", 1), (sheet.outer, "outer", -1)):
        xyz = np.column_stack([uv[keep], field[keep]])
        p = xyz @ mat.T + shift

        def side(d):
            return map_coordinates(
                np.asanyarray(ct.dataobj),
                (p + mat[:, 2] * d).T,
                order=1,
                output=np.float32,
                cval=np.nan,
            )

        diff = side(sign) - side(-sign)
        valid = np.isfinite(diff)
        out[name + "_delta_hu"] = float(np.median(diff[valid])) if valid.any() else None
        out[name + "_positive_fraction"] = float((diff > 0).mean())
    return out


def _patch(row, sheet):
    # The published patch can be used without the voxel files. Check every
    # nominal ray after compression, including the sign of missing margins.
    packed = sheet.pack()
    data = Envelope.unpack(packed)
    u, v = sheet.coordinates()
    keep = sheet.window()
    residuals = [
        np.max(np.abs(field[keep] - test))
        for field, test in zip(
            (sheet.outer, sheet.inner), data.at(u[keep], v[keep]), strict=True
        )
    ]
    if not np.all(np.asarray(residuals) <= 0.000501):
        raise RangeError("incomplete_patch")
    row["patch"] = packed
    row["packing_error_mm"] = float(max(residuals))


def measure(code, root, *, refine):
    """Produce six dispositions per scan, including absent or incomplete targets."""
    labels, affine, ct = load_pair(code)
    basis = RSP_FROM_RAS @ affine[:3, :3]
    rows = []
    root.mkdir(parents=True, exist_ok=True)
    for level in LEVELS:
        try:
            frame = local_frame(labels, level, basis)
            scout = posterior(labels, level, frame)
        except RangeError as error:
            rows.extend(
                dict(site=key(code, level, s), status=str(error)) for s in SIDES
            )
            continue
        for side in SIDES:
            row = dict(site=key(code, level, side))
            rows.append(row)
            try:
                site = landmark(scout, side)
                p = extract(labels, level, frame, site)
                stats = metrics(p.sheet)
                limits = uncertainty(p.sheet, p.to_tool)
            except RangeError as error:
                row["status"] = str(error)
                continue
            # The primary window is the swept footprint. Keep the corners as
            # a separate measurement, without using them to select the site.
            try:
                row["rectangle"] = dict(
                    nominal=metrics(p.sheet, rectangle=True),
                    half_voxel=uncertainty(p.sheet, p.to_tool, rectangle=True),
                )
            except RangeError as error:
                row["rectangle"] = dict(status=str(error))
            ci, cj = (s // 2 for s in p.sheet.outer.shape)
            entry = site.origin + axis_frame(side)[:, 2] * p.sheet.outer[ci, cj]
            if (
                not site.low <= entry[1] <= (site.low + site.high) / 2
                or entry[0] * side <= site.edge
            ):
                row["status"] = "entry_outside_target"
                continue
            row.update(
                status="measured",
                entry_arch_fraction=float(
                    (entry[1] - site.low) / (site.high - site.low)
                ),
                entry_lateral_mm=float(entry[0] * side - site.edge),
                nominal=stats,
                half_voxel=limits,
                center_rsp_mm=site.origin.tolist(),
                ridge_mm=site.edge,
                arch_mm=[site.low, site.high],
                clearance_mm=p.min_gap,
                obstructed_fraction=p.obstructed_fraction,
                asymmetry=frame.asymmetry,
                ct_check=ct_check(ct, affine, frame, site, p.sheet),
                surface_sha256=fingerprint(p.sheet),
            )
            try:
                _patch(row, p.sheet)
            except RangeError as error:
                row["patch_missing"] = str(error)
            if refine:
                row["controls"] = controls(frame, site, p, stats)
                try:
                    fine = metrics(
                        extract(labels, level, frame, site, resolution=0.1).sheet
                    )
                    row["quadrature_delta"] = {
                        k: fine[k] - v for k, v in stats.items() if isinstance(v, float)
                    }
                except RangeError as error:
                    row["quadrature_missing"] = str(error)
            np.savez_compressed(
                root / (row["site"] + ".npz"),
                outer=p.sheet.outer,
                inner=p.sheet.inner,
                pitch=p.sheet.pitch,
            )
    return dict(
        case=code, spacing_mm=np.linalg.norm(basis, axis=0).tolist(), windows=rows
    )


def _quantile(rows):
    return dict(
        zip(
            ("min", "q1", "median", "q3", "max"),
            np.percentile(rows, [0, 25, 50, 75, 100]).tolist(),
            strict=True,
        )
    )


def summarize(rows):
    n = [r["nominal"] for r in rows]
    pairs = [(r["nominal"], r["half_voxel"]) for r in rows if r["half_voxel"]["inward"]]
    summary = dict(measured=len(n), paired=len(pairs))
    if n:
        summary["nominal"] = {
            key: _quantile([v[key] for v in n])
            for key in n[0]
            if not key.endswith("_slope")
        }
        summary["thinner_cranially"] = sum(
            r["outer_slope"][1] < r["inner_slope"][1] for r in n
        )
    if pairs:
        summary["max_abs_shift"] = {
            k: _quantile(
                [
                    max(abs(limits[d][k] - v[k]) for d in ("inward", "outward"))
                    for v, limits in pairs
                ]
            )
            for k in summary["nominal"]
        }
        summary["local_lower"] = {
            k: _quantile([p[k] for _, p in pairs])
            for k in ("min_range_mm", "min_inner_span_mm")
        }
        summary["positive_min_range"] = sum(p["min_range_mm"] > 0 for _, p in pairs)
        summary["positive_min_inner_span"] = sum(
            p["min_inner_span_mm"] > 0 for _, p in pairs
        )
        summary["min_inner_span_above_0.6"] = sum(
            p["min_inner_span_mm"] > 0.6 for _, p in pairs
        )
    return summary


def archive(split, scans):
    if tuple(r["case"] for r in scans) != SPLITS[split]:
        raise ValueError(f"Expected complete {split} split in fixed order")
    rows = []
    for r in scans:
        if [w["site"] for w in r["windows"]] != [
            key(r["case"], lvl, s) for lvl in LEVELS for s in SIDES
        ]:
            raise ValueError("Missing or duplicate window")
        rows.extend(w for w in r["windows"] if w["status"] == "measured")
    groups = {
        f"L{lvl - 19}": summarize(
            [r for r in rows if r["site"].split("-")[1] == f"L{lvl - 19}"]
        )
        for lvl in LEVELS
    }
    return dict(
        format="laminar-window/1",
        source=ATTRIBUTION,
        split=split,
        patch_axes="u, v indices from (-5, -6.4) mm at 0.2 mm spacing. Heights along outward tool axis in micrometres. Null outside support.",
        scans=scans,
        summary=dict(all=summarize(rows), **groups),
        rectangle_summary=summarize(
            [r["rectangle"] for r in rows if "nominal" in r["rectangle"]]
        ),
    )


def run(split, root, workers):
    if not 1 <= workers <= 5:
        raise ValueError("Use one to five CPU workers")
    with ProcessPoolExecutor(workers) as pool:
        scans = list(
            pool.map(
                partial(measure, root=root, refine=split == "development"),
                SPLITS[split],
            )
        )
    result = archive(split, scans)
    path = root / (split + ".json")
    path.write_text(
        json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    )
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=3)
    args = p.parse_args()
    result = run("development", args.root, args.workers)
    print(json.dumps(result["summary"]["all"], indent=2))


if __name__ == "__main__":
    main()
