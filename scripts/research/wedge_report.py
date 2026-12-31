"""Audit the CPU receipts, screen the swept tool and export public measurements.

Per-trajectory encoder histories, CT voxels and neighbouring masks stay local.
The report can also be re-counted entirely from the public numerical JSON.
"""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from drillbench.studio.laminar_window import axis_frame, disk
from drillbench.studio.wedge import Envelope, fit_planes
from .laminar_measure import ATTRIBUTION, SPLITS
from .wedge_access import STRUCTURES, screen, LIMIT
from .wedge_cut import AREA, GAP, Recorder
from .wedge_pose import Mount, Curved
from .wedge_study import (
    ROOT,
    curve_path,
    fingerprint,
    jobs,
    paths,
    sites,
    stamp,
    windows,
)

STOP_GAPS = (0.1, 0.2, 0.3, 0.6, 1.0)
MULTI = {"flat", "mean", "plan", "alarm", "avoid"}


def pack(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )


def digest(obj):
    return sha256(pack(obj).encode()).hexdigest()


def clearance(row):
    if row["reason"] in ("stem", "stalled") or row["shaft_s"] is not None:
        return False
    a = row["access"]
    return a is None or all(x is not None and x > 0 for x in a.values())


def uncertainty(clearances, half_spacing):
    """Screen the sign of the closest approach, not a statistical error bar."""
    observed = [v for v in clearances.values() if v is not None]
    return bool(observed) and abs(min(observed)) <= half_spacing


def assess(rows):
    if not rows:
        raise ValueError("No trials")

    def hits(field, g=GAP):
        return sum(r[field] >= g for r in rows)

    def good(r):
        return r["target_s"] is not None and r["peak_mm"] < GAP

    def finished(r, target):
        return r[target] is not None and r["end_peak_mm"] < GAP and clearance(r)

    def early(r, k):
        return r[k] is not None and (
            r["first_s"] is None or r[k] < r["first_s"] - 1.0e-9
        )

    def detected(fn):
        return (
            sum(fn(r) for r in rows)
            if all(r.get("monitor", True) for r in rows)
            else None
        )

    n = len(rows)
    opened = sum(r["target_s"] is not None for r in rows)
    return dict(
        n=n,
        opened=opened,
        short=n - opened,
        hit=hits("peak_mm"),
        hit_short=sum(r["target_s"] is None and r["peak_mm"] >= GAP for r in rows),
        unobserved=sum(
            any(x is None for x in (r["access"] or {}).values()) for r in rows
        ),
        interference=sum(
            any(x is not None and x <= 0 for x in (r["access"] or {}).values())
            for r in rows
        ),
        stem=sum(r["reason"] == "stem" for r in rows),
        stalled=sum(r["reason"] == "stalled" for r in rows),
        gaps=[hits("peak_mm", g) for g in STOP_GAPS],
        end_hit=hits("end_peak_mm"),
        joint=sum(good(r) for r in rows),
        blocked=sum(not clearance(r) for r in rows),
        unresolved=sum(r.get("near_boundary", False) for r in rows),
        accessible=sum(good(r) and clearance(r) for r in rows),
        finish=sum(finished(r, "target_s") for r in rows),
        fixed_finish=sum(finished(r, "fixed_target_s") for r in rows),
        fixed_opened=sum(r["fixed_target_s"] is not None for r in rows),
        fixed_hit=hits("fixed_peak_mm"),
        fixed_joint=sum(
            r["fixed_target_s"] is not None and r["fixed_peak_mm"] < GAP for r in rows
        ),
        signals=detected(lambda r: r["alarm_s"] is not None),
        early=detected(lambda r: early(r, "alarm_s")),
        early_action=detected(lambda r: early(r, "packet_s")),
        missed=detected(lambda r: r["alarm_s"] is None and r["first_s"] is not None),
        first=sum(r["first_s"] is not None for r in rows),
        median_peak_mm=float(np.median([r["peak_mm"] for r in rows])),
        median_s=float(np.median([r["elapsed_s"] for r in rows])),
    )


def table(records, group, kind):
    results = defaultdict(list)
    for item in records:
        if item["job"]["group"] == group and item["job"]["kind"] == kind:
            for name, row in item["results"].items():
                results[name].append(row)
    return dict(results)


def paired(records):
    by = defaultdict(lambda: defaultdict(dict))
    for item in records:
        j = item["job"]
        if j["group"] != "nominal":
            continue
        for key, r in item["results"].items():
            dest = by[j["kind"]][key]
            if j["site"] in dest:
                raise ValueError("Duplicate measurement")
            dest[j["site"]] = r
    ref = set(by["plate"]["flat"])
    if not ref or set(by["wedge"]["flat"]) != ref:
        raise ValueError("Missing matched control")
    result = {}
    for kind, methods in by.items():
        result[kind] = {}
        for name, cases in methods.items():
            if set(cases) != ref:
                raise ValueError("Unpaired sample")
            result[kind][name] = assess(list(cases.values()))
    return result


def sensitivity(records):
    # Signed trials remain in the raw records. Pool only equal magnitudes.
    groups = defaultdict(lambda: defaultdict(list))
    for item in records:
        j = item["job"]
        if j["group"] not in ("nominal", "offset") or j["kind"] != "wedge":
            continue
        error = j["offset"]
        key = f"{abs(error['shift_mm']):g}/{abs(error['pitch_deg']):g}"
        for name, r in item["results"].items():
            groups[key][name].append(r)
    return {
        key: {k: assess(v) for k, v in group.items()} for key, group in groups.items()
    }


def limits(counts):
    """Last contiguous tested magnitude with a clean result on *every* case."""
    upto = None
    for magnitude, ok, n in sorted(counts):
        if ok != n or n < 1:
            break
        upto = magnitude
    return upto


def robustness(metrics):
    """Separate one-axis sweeps, never a joint bound or an interpolated fit."""
    out = {}
    for name in metrics["0/0"]:
        trial = {}
        for i, k in enumerate(("shift_mm", "pitch_deg")):
            for check, tag in (
                ("joint", ""),
                ("accessible", "access_"),
                ("fixed_joint", "fixed_"),
                ("finish", "finish_"),
                ("fixed_finish", "fixed_finish_"),
            ):
                counts = []
                for q, d in metrics.items():
                    z = tuple(map(float, q.split("/")))
                    if z[1 - i] == 0:
                        counts.append((z[i], d[name][check], d[name]["n"]))
                trial[tag + k] = limits(counts)
        out[name] = trial
    return out


@lru_cache(maxsize=8)
def _cloud(path):
    with np.load(path, allow_pickle=False) as f:
        return {
            k: (f[k] if k + "_available" not in f or f[k + "_available"] else None)
            for k in STRUCTURES
        }


def replay_depth(data, face):
    """Change only the reference surface. Keep the recorded motion and area clock."""
    r = Recorder(face)
    r.append(data[:, :3], *data[:, 3:].T)
    return r.finish()


def _verify(record, data, face):
    if (
        fingerprint(data) != record["trace"]
        or data.ndim != 2
        or data.shape[1] != 6
        or not np.isfinite(data).all()
        or (np.diff(data[:, 3]) <= 0).any()
        or (np.diff(data[:, 4:], axis=0) < -1.0e-8).any()
    ):
        raise ValueError("Invalid trace")
    # Re-count both areas at each individual step, retaining shortened
    # steps after a rejected contact trial and any position after 8 mm².
    for key, value in replay_depth(data, face).items():
        if record[key] != value:
            raise ValueError("Inconsistent score " + key)


def audit(root, job):
    path, raw = paths(root, job)
    item = json.loads(path.read_text())
    cfg = dict(job=asdict(job), seed=job.seed, physics=stamp())
    mount = Mount(job.sample, normal=job.mode == "normal", error=job.offset)
    face = mount
    extra = curve_path(root, job)
    if job.kind == "curved":
        with np.load(extra, allow_pickle=False) as f:
            face = Curved(f["top"], f["base"], float(f["pitch"]))
            cfg["surface"] = fingerprint(np.stack([f["top"], f["base"]]))
    if item["input"] != cfg or item["angle_deg"] != mount.turn_deg:
        raise ValueError("Wrong input or mechanics")
    modes = MULTI if job.mode == "flat" else {job.mode}
    with np.load(raw, allow_pickle=False) as archive:
        if set(archive.files) != modes or set(item["results"]) != modes:
            raise ValueError("Missing policy")
        for name, record in item["results"].items():
            trace = archive[name]
            _verify(record, trace, face)
            if job.kind == "curved":
                # Separate the local residual from a change in arm motion.
                record["on_plane_mm"] = replay_depth(trace, mount)["peak_mm"]
            record["monitor"] = name in ("alarm", "avoid")
            record["access"] = None
            if job.kind in ("wedge", "curved"):
                record["access"] = {
                    k: (None if points is None else screen(points, trace[:, :3], mount))
                    for k, points in _cloud(extra).items()
                }
    return dict(
        key=job.key,
        job=asdict(job),
        angle_deg=mount.turn_deg,
        seed=job.seed,
        surface=cfg.get("surface"),
        results=item["results"],
    )


def approach(wedge, side):
    """Absolute axis in right/superior/posterior coordinates and the required entry.

    The centreline pierces the upper *plane* at this point when the inner
    target stays fixed. This is separate from the clearance of the shaft.
    """
    m = Mount(wedge, normal=True)
    axis = axis_frame(side) @ m.axes[:, 2]
    p = m.to_bone([0.0, 0.0, m.surface])
    return dict(
        tilt_deg=m.turn_deg,
        posterior_deg=float(np.degrees(np.arccos(np.clip(axis[2], -1, 1)))),
        axis_rsp=axis.tolist(),
        entry_xy_mm=p[:2].tolist(),
        entry_shift_xy_mm=float(np.linalg.norm(p[:2])),
        entry_in_window=bool(disk(*p[:2])),
    )


def design(doc):
    measurements = {}
    for site, row in sites(doc).items():
        fit = fit_planes(Envelope.unpack(row["patch"]))
        side = -1 if site.endswith("-L") else 1
        measurements[site] = dict(
            half_spacing_mm=next(
                max(scan["spacing_mm"]) / 2
                for scan in doc["scans"]
                if scan["case"] == site[:3]
            ),
            **approach(fit.wedge, side),
            inner_rms_mm=fit.rms_mm[1],
            inner_residual_mm=fit.peak_mm[1],
            native_range_mm=row["nominal"]["range_mm"],
            native_inner_span_mm=row["nominal"]["inner_span_mm"],
        )
    missing = {
        r["site"]: r.get("patch_missing", r["status"])
        for s in doc["scans"]
        for r in s["windows"]
        if "-L4-" in r["site"] and r["site"] not in measurements
    }
    return dict(measured=measurements, excluded=missing)


def archive(doc, root):
    records = [audit(root, j) for j in jobs(doc)]
    geometry = design(doc)
    for item in records:
        for record in item["results"].values():
            if record["access"] is not None:
                half = geometry["measured"][item["job"]["site"]]["half_spacing_mm"]
                record["near_boundary"] = uncertainty(record["access"], half)
    metrics = sensitivity(records)
    return dict(
        format="laminar-cut/1",
        split=doc["split"],
        source={
            **ATTRIBUTION,
            "adaptation": "Two fitted planes, projected openings and CPU mechanics derived from the laminar windows.",
        },
        physics=stamp(),
        windows_sha256=digest(doc),
        trace_list_sha256=digest(records),
        gap_mm=GAP,
        goal_mm2=AREA,
        clearance_cap_mm=LIMIT,
        gaps_mm=STOP_GAPS,
        geometry=geometry,
        nominal=paired(records),
        offsets=metrics,
        all_cases=robustness(metrics),
        traces=records,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--split", choices=SPLITS, default="development")
    args = p.parse_args()
    result = archive(windows(args.split), args.root)
    dest = args.root / ("wedge-" + args.split + ".json")
    dest.write_text(pack(result) + "\n")
    print(len(result["traces"]), result["trace_list_sha256"])


if __name__ == "__main__":
    main()
