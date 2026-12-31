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
from . import wedge_passes as wp
from . import wedge_sight as sight
from . import wedge_dock as dock
from .wedge_cut import AREA, GAP, Recorder
from .wedge_pose import Mount, Curved
from .wedge_study import (
    ROOT,
    controller_stamp,
    curve_path,
    extended_input,
    height_names,
    targets,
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
        end_joint=sum(
            r["target_s"] is not None and r["end_peak_mm"] < GAP for r in rows
        ),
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
        median_total_s=float(
            np.median([r.get("total_s", r["elapsed_s"]) for r in rows])
        ),
        resets=sum(r.get("reset_mm") is not None for r in rows),
        inspections=sum(len(r.get("checks", [])) for r in rows),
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


def force_summary(rows):
    """Did the arm notice an opening by the end of its first open traverse?"""
    counts = assess(rows)
    direct = late = bad = 0
    for row in rows:
        readings = row["readings"]
        if any(
            x["force_n"] + x["mean_s"] * row["drift_n_s"] <= 0 for x in readings[:-2]
        ):
            bad += 1
        when = row["first_s"]
        if when is None or row["alarm_s"] is None or row["alarm_s"] < when - 1e-9:
            continue
        if any(x["end_s"] >= when - 1e-9 for x in readings[:-1]):
            late += 1
        else:
            direct += 1
    return dict(**counts, on_pass=direct, late=late, nonpositive=bad)


def drifts(records):
    methods = table(records, "nominal", "wedge")
    return {
        name: force_summary(group)
        for name, group in methods.items()
        if name == "passes" or name.startswith("passes_")
    }


def withdrawal(records):
    """Count switches on paired trials. Keep failures on both sides."""
    pairs = [
        (m["passes"], m["guard"]) for row in records if "guard" in (m := row["results"])
    ]
    changed = [(a, b) for a, b in pairs if b["lift_early"]]
    saved = [a["elapsed_s"] - b["elapsed_s"] for a, b in changed]

    def change(criterion):
        avoided = sum(criterion(a) and not criterion(b) for a, b in pairs)
        incurred = sum(not criterion(a) and criterion(b) for a, b in pairs)
        return avoided, incurred

    hit, added = change(lambda r: r["peak_mm"] >= GAP)
    late, added_late = change(lambda r: r["end_peak_mm"] >= GAP)
    lost, gained = change(lambda r: r["target_s"] is not None)
    return dict(
        n=len(pairs),
        withdrew=len(changed),
        avoided_hit=hit,
        new_hit=added,
        avoided_end_hit=late,
        new_end_hit=added_late,
        lost_goal=lost,
        new_goal=gained,
        median_saved_s=float(np.median(saved)) if saved else None,
    )


def sensitivity(records, *, signed=False):
    # Report both directions before pooling equal error magnitudes.
    groups = defaultdict(lambda: defaultdict(list))
    for item in records:
        j = item["job"]
        if j["group"] not in ("nominal", "offset") or j["kind"] != "wedge":
            continue
        error = j["offset"]
        z, p = error["shift_mm"], error["pitch_deg"]
        key = f"{z:g}/{p:g}" if signed else f"{abs(z):g}/{abs(p):g}"
        for name, r in item["results"].items():
            # The 0.55 mm cross-check covers only three development settings.
            if not name.endswith("55") and not name.startswith("passes_"):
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
                trial[tag + k] = limits(counts) if len(counts) > 1 else None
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


def _clock(record, name, motion, mount):
    """Reconstruct every optical bit at the observed instant of withdrawal."""
    from .wedge_anchor import INSPECTIONS, INSPECTION_SECONDS
    from drillbench.studio.lamina import RADIUS

    wait = 0.0
    seen = False
    key = name.removesuffix("_55")
    for check in record["checks"]:
        if key not in INSPECTIONS or seen:
            raise ValueError("Invalid inspection sequence")
        t = check["at_s"] - wait
        i = int(np.argmin(abs(motion[:, 3] - t)))
        x, y, z = motion[i, :3]
        if abs(motion[i, 3] - t) > 1e-7 or check["motion_s"] <= 0:
            raise ValueError("Invalid observation clock")
        top, _, nz, _ = mount.profile(x, y)
        if z < top + RADIUS / nz:
            raise ValueError("Inspection below the exterior")
        seen = bool(motion[i, 4] + 1e-9 >= INSPECTIONS[key])
        if check["seen"] != seen:
            raise ValueError("Inconsistent aperture bit")
        wait += max(0.0, INSPECTION_SECONDS - check["motion_s"])
    if record["wait_s"] != wait or record["total_s"] != record["elapsed_s"] + wait:
        raise ValueError("Inconsistent inspection clock")
    if record["reason"] == "inspected" and not seen:
        raise ValueError("Height reset without an opening")


def _pass_check(row, name, trace, mount, job):
    """Score the prefix only after checking that the decision was sensor-only."""
    wp.verify(row, wp.variants(job)[name], guard=name == "guard")
    times = trace[:, 3]
    peak = None
    for r in row["readings"]:
        i = int(np.argmin(abs(times - r["end_s"])))
        if abs(times[i] - r["end_s"]) > 1e-7:
            raise ValueError("Pass decision outside the encoder history")
        if row["alarm_s"] == r["end_s"]:
            peak = float(np.max(mount.depth(trace[: i + 1, :3])))
    row["decision_peak_mm"] = peak


def verify_guard(rows, raw):
    """The withdrawal control must really share the trajectory up to the drop."""
    before, after = rows["passes"], rows["guard"]
    for key in ("pass_ratio", "readings", "alarm_s", "decision_peak_mm"):
        if before[key] != after[key]:
            raise ValueError("Different pass observations")
    if not after["lift_early"]:
        if before != after:
            raise ValueError("Changed an unguarded motion")
        return
    with np.load(raw, allow_pickle=False) as stream:
        a, b = stream["passes"], stream["guard"]
        end = after["alarm_s"] + 1.0e-8
        if not np.array_equal(a[a[:, 3] <= end], b[b[:, 3] <= end]):
            raise ValueError("Different prefixes before withdrawal")


def audit(root, job, *, include_passes=False):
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

    def check(src, filename, modes, expected, adjusted=False, sensed=False):
        if adjusted:
            names = height_names(src, job, expected)
        else:
            if src["input"] != expected:
                raise ValueError("Wrong input or mechanics")
            names = {k: k for k in modes}
        if src["angle_deg"] != mount.turn_deg:
            raise ValueError("Wrong input or mechanics")
        with np.load(filename, allow_pickle=False) as archive:
            if (
                set(archive.files) != set(names)
                or set(src["results"]) != set(names)
                or set(names.values()) != modes
            ):
                raise ValueError("Missing policy")
            mapped = {}
            for raw_name, record in src["results"].items():
                name = names[raw_name]
                mapped[name] = record
                trace = archive[raw_name]
                _verify(record, trace, face)
                if adjusted:
                    _clock(record, name, trace, mount)
                    record["planned_final_mm"] = 0.55 if name.endswith("55") else 0.45
                if sensed:
                    _pass_check(record, name, trace, mount, job)
                if job.kind == "curved":
                    record["on_plane_mm"] = replay_depth(trace, mount)["peak_mm"]
                record["monitor"] = sensed or name in (
                    "alarm",
                    "avoid",
                    "anchor",
                    "anchor55",
                )
                record["access"] = None
                if job.kind in ("wedge", "curved"):
                    record["access"] = {
                        k: (
                            None
                            if points is None
                            else screen(points, trace[:, :3], mount)
                        )
                        for k, points in _cloud(extra).items()
                    }

            src["results"] = mapped

    modes = MULTI if job.mode == "flat" else {job.mode}
    check(item, raw, modes, cfg)
    if targets(job):
        path, raw = paths(root / "height", job)
        controls = json.loads(path.read_text())
        if controls["parent"] != item["results"]["along"]["trace"]:
            raise ValueError("Different parent trajectory")
        check(controls, raw, targets(job), extended_input(cfg, job), adjusted=True)
        item["results"].update(controls["results"])
    view = None
    if include_passes and wp.rates(job):
        path, raw = paths(root / "passes", job)
        series = json.loads(path.read_text())
        check(series, raw, set(wp.variants(job)), wp.config(job), sensed=True)
        verify_guard(series["results"], raw)
        item["results"].update(series["results"])
        if job.group == "nominal":
            frame = sight.load(wp.snapshot(root, job), series["grid"])
            with np.load(raw, allow_pickle=False) as history:
                sight.verify(frame, series["results"]["passes"], history["passes"])
            view = sight.measure(frame, job.sample)
    return dict(
        key=job.key,
        job=asdict(job),
        angle_deg=mount.turn_deg,
        seed=job.seed,
        surface=cfg.get("surface"),
        sight=view,
        outer=dock.read(root, job) if include_passes and dock.eligible(job) else None,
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
    records = [audit(root, j, include_passes=True) for j in jobs(doc)]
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
        controller=controller_stamp(),
        passes=wp.stamp(),
        sight=sight.stamp(),
        dock=dock.stamp(),
        outer_visibility=sight.summary(
            [r["outer"]["sight"] for r in records if r["outer"] is not None]
        ),
        visibility=sight.summary(
            [r["sight"] for r in records if r["sight"] is not None]
        ),
        windows_sha256=digest(doc),
        trace_list_sha256=digest(records),
        gap_mm=GAP,
        goal_mm2=AREA,
        clearance_cap_mm=LIMIT,
        gaps_mm=STOP_GAPS,
        geometry=geometry,
        nominal=paired(records),
        offsets=metrics,
        by_placement=sensitivity(records, signed=True),
        sensor_drift=drifts(records),
        withdrawal=withdrawal(records),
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
