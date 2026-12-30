"""Matched offline sensitivity to non-cutting contact with the mutable stock.

This is an experimental penalty law on the same discrete guard as the rig.
No parameter has a hardware interpretation. Published tasks retain their
original drill contact and soft tissue equations and use no added penalty.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np

from ..spine.anatomy import VOL
from ..spine.arm import DT
from .core import check, score, evidence
from .coupled import shaft_radius
from .exchange import data, attribution
from .fixtures import digest
from .instrument import COUNT, Sampler, sample_project, summarize
from .rig import Rig, RigWorld, intersects

FORMAT = "drillbench.contact-study/1"
DENSITIES = (2.7, 27.0, 81.0)


def validate_density(x):
    if type(x) not in (float, int) or not 0 <= x <= 81:
        raise ValueError("Use an experimental stiffness density in [0, 81] N/mm^4")
    return float(x)


@dataclass(frozen=True)
class Wrench:
    force: np.ndarray
    moment: np.ndarray
    count: int
    depth: float
    energy: float


def penalty(delta, axis, rig, tool, density):
    """Compute the restoring force and moment about the TCP.

    delta is the occupied centre minus the tip, in mm. Axis points from the
    tip towards the shaft. Choose the larger of the sphere and capped-cylinder
    penetration fields per point. Each point contributes at most once.
    """
    k = validate_density(density) * VOL
    if tool not in ("probe", "drill"):
        raise ValueError("Contact study supports the drill and probe")
    if (
        delta.ndim != 2
        or delta.shape[1] != 3
        or axis.shape != (3,)
        or not abs(axis @ axis - 1) < 1e-8
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Invalid stock samples or tool frame")
    r = rig.radius(tool)
    h = r * rig.aspect(tool) if tool == "drill" else 0.0
    along = delta @ axis
    transverse = delta - along[:, None] * axis
    norm = np.linalg.norm(transverse, axis=1)
    fields = [shaft_radius(r) - norm, along - h, rig.reach - along]
    if tool == "probe":
        fields.append(r - np.linalg.norm(delta, axis=1))
    # Piecewise differentiable potential, with deterministic ties at seams.
    part = np.argmin(fields[:3], axis=0)
    depth = np.minimum.reduce(fields[:3])
    if tool == "probe":
        part[fields[3] > depth] = 3
        depth = np.maximum(depth, fields[3])
    inside = depth > 0
    part = part[inside]
    p = depth[inside]
    normal = np.zeros((len(p), 3))
    for i, vec in ((0, transverse), (3, delta)):
        mask = part == i
        v = vec[inside][mask]
        size = np.linalg.norm(v, axis=1)
        normal[mask] = -v / np.maximum(size[:, None], 1e-12)
    normal[part == 1] = axis
    normal[part == 2] = -axis
    force = k * p[:, None] * normal
    moment = np.cross(delta[inside], force) * 0.001
    return Wrench(
        force.sum(axis=0),
        moment.sum(axis=0),
        len(p),
        float(p.max(initial=0.0)),
        float(0.5 * k * (p @ p)),
    )


class ContactWorld(RigWorld):
    """Respect original motion gating, tool changes, wear and latency."""

    def __init__(self, lab, code, rig, density):
        self.density = validate_density(density)
        self.reaction = dict(
            contact_n=np.zeros((COUNT, 3)),
            contact_moment_nm=np.zeros((COUNT, 3)),
            depth_mm=np.zeros(COUNT),
            energy_mj=np.zeros(COUNT),
            centres=np.zeros(COUNT, dtype="i"),
        )
        super().__init__(lab, code, rig)

    def _tool_force(self, reaction):
        load = super()._tool_force(reaction)
        if self.tool == "blade":
            raise ValueError("Contact study supports the drill and probe")
        tip = self.arm.tip
        axis = self.measured_axis()
        self.arm.contact_moment_nm.fill(0.0)
        if not intersects(
            self.bone,
            self.stock.field,
            tip,
            axis,
            self.rig,
            self.tool,
            spin=self.tool == "drill",
        ):
            return load
        if intersects(
            self.bone,
            np.zeros_like(self.stock.field),
            tip,
            axis,
            self.rig,
            self.tool,
            spin=self.tool == "drill",
        ):
            raise ValueError(
                "Fixed bone or out-of-range axis falls outside the contact study"
            )
        occupied = self.stock.field >= 0.5
        change = penalty(
            self.stock.xyz[occupied] - tip, axis, self.rig, self.tool, self.density
        )
        check(change.count > 0)
        a = self.reaction
        a["contact_n"][self.tick] = change.force
        a["contact_moment_nm"][self.tick] = change.moment
        a["centres"][self.tick] = change.count
        a["depth_mm"][self.tick] = change.depth
        a["energy_mj"][self.tick] = change.energy
        self.arm.contact_moment_nm[:] = change.moment
        return load + change.force


def metrics(analysis, scores, signature):
    return dict(
        digest=signature,
        guard_samples=analysis["guard_overlap_samples"],
        min_clearance_mm=analysis["min_tool_clearance_mm"],
        peak_n=analysis["peak_n"],
        peak_protected_n=analysis["peak_protected_n"],
        tracking_mm=analysis["max_tracking_mm"],
        cut_mm3=scores["cut"],
        spill_mm3=scores["spill"],
        coverage_pct=scores["coverage"],
        peak_effort=scores["peak_effort"],
        limit_ticks=scores["limit_ticks"],
        blocked=scores["blocked"],
        max_balance=scores["max_balance"],
    )


def compare(engine, doc, density=27.0, *, baseline=None):
    density = validate_density(density)
    before = sample_project(engine, doc) if baseline is None else baseline
    check(before["document"] == doc)
    p = doc["project"]
    idx = doc["index"]
    rows = engine.trace(p, idx)
    world = ContactWorld(engine.lab, p["case"], Rig.from_json(p["rig"]), density)
    sensor = Sampler()
    world._sample_mechanics = sensor.sample
    sensor.sample(world, "reset")
    trace = [dict(request="reset", **world.record())]
    for row in rows[1:]:
        trace.append(world.step(row["request"], lag=p["lag"], render=False))
    check(sensor.count == COUNT)
    a, b = before["signals"], sensor.a
    reaction = world.reaction
    if not all(
        np.isfinite(v).all()
        for d in [b, reaction]
        for v in d.values()
        if v.dtype.kind == "f"
    ):
        raise RuntimeError("Nonfinite alternative")
    check(np.array_equal(a["request"], b["request"]))
    check(np.array_equal(b["guard_overlap"], reaction["centres"] > 0))
    signature = evidence(trace)
    reference = p["paths"][idx]["digest"]
    contacts = np.flatnonzero(reaction["centres"])
    first = int(contacts[0]) if len(contacts) else None
    same = COUNT if first is None or not density else first + 1
    check(np.array_equal(a["tip_mm"][:same], b["tip_mm"][:same]))
    if first is None or not density:
        check(reference == signature)
        check(all(np.array_equal(a[k], b[k]) for k in a))
    distances = np.linalg.norm(a["tip_mm"] - b["tip_mm"], axis=1)
    df = np.linalg.norm(a["force_n"] - b["force_n"], axis=1)
    forces = np.linalg.norm(reaction["contact_n"], axis=1)
    torques = np.linalg.norm(reaction["contact_moment_nm"], axis=1)
    report = dict(
        format=FORMAT,
        engine=p["engine"],
        case=p["case"],
        lag_ms=100 * p["lag"],
        density_n_mm4=density,
        first_contact_sample=first,
        reference=metrics(before["summary"], before["score"], reference),
        alternative=metrics(summarize(b), score(trace), signature),
        peak_contact_n=float(forces.max()),
        peak_contact_sample=int(forces.argmax()) if forces.any() else None,
        magnitude_impulse_ns=float(np.trapezoid(forces, dx=DT)),
        peak_contact_moment_nm=float(torques.max()),
        peak_penalty_depth_mm=float(reaction["depth_mm"].max()),
        peak_penalty_energy_mj=float(reaction["energy_mj"].max()),
        peak_tip_delta_mm=float(distances.max()),
        peak_tip_delta_sample=int(distances.argmax()) if distances.any() else None,
        peak_force_delta_n=float(df.max()),
        applied_mismatches=int((a["applied"] != b["applied"]).sum()),
    )
    return dict(
        document=doc, report=report, reference=a, alternative=b, reaction=reaction
    )


def save(result, folder):
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(exist_ok=True, parents=True)
    tmp = Path(mkdtemp(dir=folder.parent, prefix=".contact-"))
    try:
        a, b = result["reference"], result["alternative"]
        c = result["reaction"]
        arrays = {"a_" + k: v for k, v in a.items()}
        arrays.update({"b_" + k: v for k, v in b.items()})
        np.savez_compressed(tmp / "paired.npz", **arrays, **c)
        columns = dict(
            sample=range(COUNT),
            time_s=a["time_s"],
            request=a["request"],
            a_applied=a["applied"],
            b_applied=b["applied"],
            a_guard=a["guard_overlap"],
            b_guard=b["guard_overlap"],
            a_force_n=np.linalg.norm(a["force_n"], axis=1),
            b_force_n=np.linalg.norm(b["force_n"], axis=1),
            tip_delta_mm=np.linalg.norm(a["tip_mm"] - b["tip_mm"], axis=1),
            a_cut_mm3=a["cut_mm3"],
            b_cut_mm3=b["cut_mm3"],
        )
        for name, values in c.items():
            if values.ndim == 1:
                columns[name] = values
            else:
                for i, axis in enumerate("xyz"):
                    columns[name + "_" + axis] = values[:, i]
        with (tmp / "paired.csv").open("w", encoding="utf-8", newline="") as handle:
            out = csv.writer(handle)
            out.writerow(columns)
            out.writerows(zip(*columns.values(), strict=True))
        doc = result["document"]
        (tmp / "project.json").write_bytes(data(doc))
        (tmp / "README.txt").write_text(
            README + attribution(doc["project"]["case"]), encoding="utf-8"
        )
        sha = {f.name: digest(f) for f in sorted(tmp.iterdir())}
        (tmp / "contact.json").write_bytes(data(dict(result["report"], sha256=sha)))
        tmp.rename(folder)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


README = """Experimental stock contact sensitivity. No clinical calibration or ranking.
Use project.json to replay the reference and density_n_mm4 for the alternative.
Both receive the same requested actions. Force at sample i and the additional
moment about the tip act on the next 2 ms arm step. Coordinates in fixture mm.
paired.npz contains full 500 Hz arrays a_ (reference) and b_ (alternative),
plus the extra restoring wrench, nonnegative penalty depth, potential in
N mm and number of occupied centres. paired.csv has scalar and vector summaries.
No contact against the rotating head is added. Only the shaft and probe on
mutable stock are supported. No friction, plasticity or fracture is modelled.
"""
