"""Offline 500 Hz mechanical audit on an independently replayed branch."""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np

from ..atlas.env import MAX_STEPS
from ..spine.anatomy import VOL
from ..spine.arm import DT
from .catalog import clean_document
from .core import check, evidence, score
from .exchange import attribution, data
from .fixtures import digest
from .rig import Rig, RigWorld, intersects

FORMAT = "drillbench.mechanics/1"
COUNT = MAX_STEPS * 50 + 1

# Scalar and fixed-width fields. Quaternions are xyzw.
VECTORS = {
    "tip_mm": "xyz",
    "target_mm": "xyz",
    "axis": "xyz",
    "orientation": "xyzw",
    "force_n": "xyz",
    "bone_n": "xyz",
    "tissue_n": "xyz",
    "q_rad": "123456",
    "velocity_rad_s": "123456",
    "torque_nm": "123456",
}
SCALARS = (
    "time_s",
    "rotor",
    "cut_mm3",
    "overrun_mm3",
    "clearance_mm",
    "ligament_n",
    "protected_n",
    "tracking_mm",
)
NAMES = ("request", "applied", "tool")


def tip_clearance(w):
    axis = w.measured_axis()
    extent = w._radius() * np.sqrt(1 + (w.rig.aspect(w.tool) ** 2 - 1) * axis[2] ** 2)
    if w.tool == "blade":
        extent = np.abs(w.arm.data.xmat[w.arm.tool].reshape(3, 3)[2]) @ [
            0.21,
            0.85,
            0.80,
        ]
    return float(w.arm.tip[2] - w.bone.limit - extent)


class Sampler:
    def __init__(self):
        self.a = {
            name: np.empty((COUNT, len(labels))) for name, labels in VECTORS.items()
        }
        self.a.update({name: np.empty(COUNT) for name in SCALARS})
        self.a.update({name: np.empty(COUNT, dtype="U16") for name in NAMES})
        self.a.update(
            guard_overlap=np.empty(COUNT, dtype=bool), step=np.empty(COUNT, dtype="i")
        )
        self.count = 0
        self.overlaps = []

    def sample(self, w, request):
        a = self.a
        i = w.tick
        check(i == self.count)
        self.count += 1
        state = w.arm.data
        tip = w.arm.tip
        axis = w.measured_axis()
        a["time_s"][i] = i * DT
        a["step"][i] = (i + 49) // 50
        a["request"][i] = request
        a["applied"][i] = w.last
        a["tool"][i] = w.tool
        a["rotor"][i] = w.rotor
        a["tip_mm"][i] = tip
        a["target_mm"][i] = w.target
        a["axis"][i] = axis
        a["orientation"][i] = state.xquat[w.arm.tool, [1, 2, 3, 0]]
        a["force_n"][i] = w.force
        a["tissue_n"][i] = w.tissue.force
        a["bone_n"][i] = w.force - w.tissue.force
        a["ligament_n"][i] = w.tissue.load
        a["protected_n"][i] = w.tissue.protected
        a["q_rad"][i] = state.qpos
        a["velocity_rad_s"][i] = state.qvel
        a["torque_nm"][i] = state.ctrl
        a["cut_mm3"][i] = len(w.stock.removed) * VOL
        a["overrun_mm3"][i] = w.stock.spill * VOL
        a["clearance_mm"][i] = tip_clearance(w)
        a["tracking_mm"][i] = np.linalg.norm(tip - w.target)
        # Use measured pose after integrating and the actual stock after wear.
        # Exempt the drill head (it engages the solid even during rundown).
        a["guard_overlap"][i] = intersects(
            w.bone, w.stock.field, tip, axis, w.rig, w.tool, spin=w.tool == "drill"
        )
        if a["guard_overlap"][i]:
            # Skip the stock to distinguish a fixed-CT hit from a stock-only hit.
            fixed = intersects(
                w.bone,
                np.zeros_like(w.stock.field),
                tip,
                axis,
                w.rig,
                w.tool,
                spin=w.tool == "drill",
            )
            commanded = intersects(
                w.bone,
                w.stock.field,
                w.target,
                w.axis,
                w.rig,
                w.tool,
                spin=w.tool == "drill",
            )
            self.overlaps.append(
                dict(
                    sample=i,
                    tool=w.tool,
                    applied=w.last,
                    source="fixed" if fixed else "stock",
                    commanded=commanded,
                )
            )


def summarize(a):
    magnitude = np.linalg.norm(a["force_n"], axis=1)
    k = int(np.argmax(magnitude))
    peak = float(magnitude[k])
    distance = np.diff(a["tip_mm"], axis=0)
    midpoint = (a["force_n"][:-1] + a["force_n"][1:]) * 0.5
    overlap = np.flatnonzero(a["guard_overlap"])
    crossing = np.flatnonzero(a["clearance_mm"] < 0)
    drill = a["tool"] == "drill"
    return dict(
        samples=len(magnitude),
        sample_hz=round(1 / DT),
        peak_n=peak,
        peak_time_s=float(a["time_s"][k]),
        observed_10hz_peak_n=float(magnitude[::50].max()),
        peak_missed_n=peak - float(magnitude[::50].max()),
        path_mm=float(np.linalg.norm(distance, axis=1).sum()),
        signed_work_against_reaction_mj=-float(np.sum(midpoint * distance)),
        reaction_magnitude_impulse_ns=float(np.trapezoid(magnitude, dx=DT)),
        max_tracking_mm=float(a["tracking_mm"].max()),
        min_drill_clearance_mm=float(a["clearance_mm"][drill].min()),
        min_tool_clearance_mm=float(a["clearance_mm"].min()),
        first_crossing_s=float(a["time_s"][crossing[0]]) if len(crossing) else None,
        crossing_samples=len(crossing),
        guard_overlap_samples=len(overlap),
        first_overlap_s=float(a["time_s"][overlap[0]]) if len(overlap) else None,
        peak_protected_n=float(a["protected_n"].max()),
    )


def sample_project(engine, doc, *, observations=None):
    clean_document(doc)
    p = doc["project"]
    idx = doc["index"]
    if "rig" not in p:
        raise ValueError("Mechanical sampling requires a rig project")
    expected = engine.trace(p, idx)
    w = RigWorld(engine.lab, p["case"], Rig.from_json(p["rig"]))
    sampler = Sampler()
    w._sample_mechanics = sampler.sample
    sampler.sample(w, "reset")
    replay = [dict(request="reset", **w.record())]
    for row in expected[1:]:
        if observations is not None:
            from .sdk import observation

            observations.append(observation(w, p["lag"]))
        replay.append(w.step(row["request"], lag=p["lag"], render=False))
    check(sampler.count == COUNT)
    check(evidence(replay) == p["paths"][idx]["digest"])
    summary = summarize(sampler.a)
    check(abs(summary["peak_n"] - expected[-1]["peak_n"]) < 1e-9)
    check(all(np.isfinite(a).all() for a in sampler.a.values() if a.dtype.kind == "f"))
    return dict(
        format=FORMAT,
        document=doc,
        summary=summary,
        score=score(expected),
        signals=sampler.a,
        overlaps=sampler.overlaps,
    )


def save_audit(result, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(mkdtemp(dir=out.parent, prefix=".signals-"))
    try:
        signals = result["signals"]
        np.savez_compressed(tmp / "signals.npz", **signals)
        columns = {"tick": range(len(signals["step"]))}
        for name in ("time_s", "step", *NAMES, *VECTORS, *SCALARS[1:], "guard_overlap"):
            value = signals[name]
            if name in VECTORS:
                for i, suffix in enumerate(VECTORS[name]):
                    columns[f"{name}_{suffix}"] = value[:, i]
            else:
                columns[name] = value
        with (tmp / "signals.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns.keys())
            writer.writerows(zip(*columns.values(), strict=True))
        (tmp / "project.json").write_bytes(data(result["document"]))
        (tmp / "README.txt").write_text(
            README + attribution(result["document"]["project"]["case"])
        )
        metadata = {k: v for k, v in result.items() if k not in ("signals", "document")}
        hashes = {p.name: digest(p) for p in sorted(tmp.iterdir())}
        (tmp / "audit.json").write_bytes(data(dict(metadata, sha256=hashes)))
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


README = """Synthetic mechanical audit. No hardware interface or clinical calibration.
Signals include reset at t=0, then every 2 ms through 10.5 s. Requests and applied
commands belong to the 100 ms interval ending at the indicated step. The tissue
network updates every 4 ms and its reaction is held between updates. Joint values
in radians, torque commands in N m. Positions in fixture mm, orientation xyzw
and axis from tool centre towards the shaft. Bone and tissue reactions sum to the
force on the tool. Work uses a trapezoidal line integral of minus that reaction.
The magnitude impulse uses the norm, not a component or net vector.
Clearance projects the end ellipsoid or the oriented blade box onto the fixture
normal. guard_overlap uses a conservative sphere for the blade and tests fixed
voxel samples and the remaining stock at measured poses. For the drill in stock
it tests the shaft beyond the rotating envelope. For other tools it includes the
head. Zero margin, 0.5 mm fixed-sample expansion. This is a discrete diagnostic,
not continuous surface collision detection, arm clearance or a safety certificate.
No ranking depends on this export. 10 Hz traces and 500 Hz samples share a replay.
"""
