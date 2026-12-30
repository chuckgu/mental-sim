"""Isolated state capture within a 100 ms request, without interpolating frames."""

from __future__ import annotations

from base64 import b64decode
from io import BytesIO
from pathlib import Path
import shutil
from tempfile import mkdtemp

import numpy as np

from ..atlas.section import SIZE, pixel
from ..spine.anatomy import STEP, VOL
from ..spine.arm import DT
from .catalog import clean_document
from .core import check, integer
from .coupled import shaft_radius
from .exchange import CHANNELS, attribution, data, state_arrays
from .fixtures import digest
from .instrument import COUNT, tip_clearance
from .observations import sensor
from .rig import GRID_ORIGIN, Rig, RigWorld, fixed_grid, intersects

FORMAT = "drillbench.instant/1"
EVENTS = ("guard", "crossing", "protected", "force", "tracking")


def select(audit, event):
    a = audit["signals"]
    if event == "force":
        return int(np.argmax(np.linalg.norm(a["force_n"], axis=1)))
    if event == "tracking":
        return int(np.argmax(a["tracking_mm"]))
    if event not in EVENTS:
        raise ValueError("Unknown mechanical event")
    mask = {
        "guard": a["guard_overlap"],
        "crossing": a["clearance_mm"] < 0.0,
        "protected": a["protected_n"] > 0.0,
    }[event]
    hits = np.flatnonzero(mask)
    if not len(hits):
        raise ValueError(f"No event on this path ({event})")
    return int(hits[0])


def witnesses(w):
    """Explain the guarded hit with an independent full-grid search.

    Return one record per occupied centre, classifying any overlap between
    non-rotating head and shaft as head. Restrict only the output list.
    """
    axis = w.measured_axis()
    if axis[2] < 0.9:
        return 0, []  # Orientation rejection has no single witness centre.
    fixed, origin = fixed_grid(w.bone)
    radius = w._radius()
    head = 1.19 if w.tool == "blade" else radius
    total = 0
    points = []
    for source, field, start, step, pad in (
        ("fixed", fixed, origin, 1.0, 0.5),
        ("stock", w.stock.field, GRID_ORIGIN, STEP, 0.0),
    ):
        rotating = source == "stock" and w.tool == "drill"
        half = head * w.rig.aspect(w.tool) + pad
        indices = np.argwhere(field >= 0.5)
        xyz = start + indices * step
        delta = xyz - w.arm.tip
        along = delta @ axis
        side = np.einsum("ij,ij->i", delta, delta) - along * along
        shaft = (
            (along > (half if rotating else 0.0))
            & (along <= w.rig.reach)
            & (side < (shaft_radius(radius) + pad) ** 2)
        )
        tip = (side / (head + pad) ** 2 + along**2 / half**2 < 1.0) & (not rotating)
        hits = np.flatnonzero(shaft | tip)
        total += len(hits)
        for i in hits[: 32 - len(points)]:
            points.append(
                dict(
                    source=source,
                    component="head" if tip[i] else "shaft",
                    xyz_mm=xyz[i].tolist(),
                    section_px=list(pixel(xyz[i, 0], xyz[i, 2])),
                    offset_y_mm=float(xyz[i, 1] - w.arm.tip[1]),
                    index=indices[i].tolist(),
                )
            )
    return total, points


def _capture(w, request, doc, arrays):
    p = doc["project"]
    step = (w.tick + 49) // 50
    axis = w.measured_axis()
    overlap = intersects(
        w.bone, w.stock.field, w.arm.tip, axis, w.rig, w.tool, spin=w.tool == "drill"
    )
    commanded = w.collision(w.target, w.tool, spin=w.tool == "drill")
    total, points = witnesses(w) if overlap else (0, [])
    if axis[2] >= 0.9 and overlap and not total:
        raise RuntimeError("No occupied centre found for reported overlap")
    frames = sensor(w)
    camera = frames["info"]
    camera["step"] = step
    meta = dict(
        format=FORMAT,
        sample=w.tick,
        time_s=w.tick * DT,
        step=step,
        tissue_sample=w.tick - w.tick % 2,
        flow_time_s=float(w.network.flow.t),
        tool=w.tool,
        request=request,
        applied=w.last,
        tip_mm=w.arm.tip.tolist(),
        target_mm=w.target.tolist(),
        axis=axis.tolist(),
        force_n=w.force.tolist(),
        tracking_mm=float(np.linalg.norm(w.arm.tip - w.target)),
        ligament_n=float(w.tissue.load),
        protected_n=float(w.tissue.protected),
        clearance_mm=tip_clearance(w),
        cut_mm3=len(w.stock.removed) * VOL,
        guard_overlap=overlap,
        commanded_overlap=commanded,
        orientation_rejected=bool(axis[2] < 0.9),
        witness_count=total,
        witnesses=points,
        section_size=SIZE,
        digests=dict(path=p["paths"][doc["index"]]["digest"], asset=p["asset"]),
        camera=camera,
    )
    result = dict(meta=meta, document=doc, **{c: frames[c] for c in CHANNELS})
    if arrays:
        buf = BytesIO()
        np.savez_compressed(buf, **state_arrays(w))
        result["arrays"] = buf.getvalue()
    return result


def instant(engine, doc, sample, *, arrays=False):
    clean_document(doc)
    p = doc["project"]
    if "rig" not in p or not integer(sample, 0, COUNT - 1):
        raise ValueError(f"Choose a rig and an integer sample from 0 to {COUNT - 1}")
    rows = engine.trace(p, doc["index"])
    w = RigWorld(engine.lab, p["case"], Rig.from_json(p["rig"]))
    result = None

    def observe(world, request):
        nonlocal result
        if world.tick == sample:
            result = _capture(world, request, doc, arrays)

    step = (sample + 49) // 50
    for k in range(1, step + 1):
        if k == step and sample % 50:
            w._snapshot = observe
        row = rows[k]
        actual = w.step(row["request"], lag=p["lag"], render=False)
        check(actual == row)
    if sample % 50 == 0:
        result = _capture(w, rows[step]["request"], doc, arrays)
    check(result is not None)
    return result


def save(result, folder):
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(mkdtemp(dir=folder.parent, prefix=".instant-"))
    try:
        for key in CHANNELS:
            (temp / f"{key}.png").write_bytes(b64decode(result[key], validate=True))
        (temp / "state.npz").write_bytes(result["arrays"])
        (temp / "project.json").write_bytes(data(result["document"]))
        (temp / "README.txt").write_text(
            README + attribution(result["document"]["project"]["case"]),
            encoding="utf-8",
        )
        hashes = {path.name: digest(path) for path in sorted(temp.iterdir())}
        (temp / "instant.json").write_bytes(data(dict(result["meta"], sha256=hashes)))
        temp.rename(folder)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


README = """Synthetic mechanical instant. No hardware or clinical use.
project.json retains the original cursor. Use instant.json sample for this view.
sample indexes the 500 Hz mechanical states including reset at zero. step is
the enclosing 100 ms request, ending at sample = 50 * step. applied includes
the command queue. Tissue and fluid use their last completed updates.
Camera, stock and positions use fixture mm. Force is synthetic N. The camera
describes depth in 0.005 mm units (0 misses) and semantic IDs before transport.
The RGB includes tracer effects. state.npz is a NumPy archive without pickles.
Each overlap witness marks an occupied sample in a discrete geometry query.
Fixed points include 0.5 mm expansion. In mutable stock the drill head is
exempt. The list contains up to 32 centres. section_px projects XYZ onto
the axial image with signed out-of-plane distance offset_y_mm relative to
the tool tip. Pixel coordinates start at the top left. commanded_overlap repeats the
same query at the target after wear, separate from the pre-step motion gate.
No continuous penetration, injury or physical contact force is inferred.
"""
