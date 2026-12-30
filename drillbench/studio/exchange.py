"""Versioned simulation artefacts. These writers never read a patient media folder."""

from __future__ import annotations

from base64 import b64decode
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import numpy as np

from ..atlas.env import MAX_STEPS
from ..atlas.network import ORIGIN, DX
from ..spine.anatomy import LO, STEP
from . import VERSION
from .bench import report
from .catalog import clean_document
from .cases import is_local
from .core import check, integer
from .observations import sensor
from .sdk import write_tape

FORMAT = "drillbench.frame/1"
SEQUENCE = "drillbench.observations/1"
CHANNELS = ("rgb", "depth", "tags", "section")
FILES = {
    "project.json",
    "report.json",
    "commands.csv",
    "trace.csv",
    "frame.json",
    "state.npz",
    "README.txt",
    *(k + ".png" for k in CHANNELS),
}


def data(obj):
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode("utf-8")


def table(rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def state_arrays(w):
    vertices, faces, normals, tags = w.geo.compose(w, w.smooth)
    stock = w.stock
    return dict(
        vertices=vertices,
        faces=faces,
        normals=normals,
        face_tags=tags,
        poses=np.asarray(w.arm.transforms()),
        initial=w.bone.initial,
        stock=stock.field,
        wear=stock.wear,
        removed=np.asarray(stock.removed, dtype="i"),
        goal=w.bone.goal,
        allowed=w.bone.allowed,
        stock_origin=LO,
        stock_step=np.array(STEP),
        fixture_to_ras=np.array(w.bone.meta["fixture_to_ras"]),
        tissue_xyz=w.tissue.rest + w.tissue.u,
        tissue_rest=w.tissue.rest,
        tissue_tags=w.tissue.ids,
        force_n=w.force,
        tip_mm=w.arm.tip,
        target_mm=w.target,
        heat=w.network.temp,
        heat_origin=ORIGIN,
        heat_step=np.array(DX),
        vessels=w.network.xyz,
        vessel_edges=np.array(w.network.edges),
        vessel_open=w.network.broken,
        seal=w.network.sealed,
        parcels=w.network.flow.parcels,
    )


README = """DrillBench Studio — synthetic research fixture, no clinical use
project.json replays the selected path and time. report.json contains scores at 10.5 s,
all paths and decision rows. commands.csv records the requested actions for this path,
including any pending at termination. trace.csv includes reset and 105 decisions.
frame.json describes the selected observation. Depth and labels are from the first
mesh hit before tracer transport. RGB includes fluid, aperture and optical effects.
State arrays are NumPy (no pickles), in right/superior/posterior mm. Positions and
forces refer to this fixture. Each pose is xyz mm then quaternion xyzw. Faces index
vertices from zero. The combined surface includes the CT, tissue and visible tool.
Grid coordinates are ijk, point_mm = origin + step * ijk. Removed indices are C-flat.
Stock thresholds at 0.5. Heat and fluid are model units. Force is synthetic N.
VerSe 2020 fixture derivatives under CC BY-SA 4.0. Labels and CT resampled,
translated, cropped and simulated. See https://github.com/anjany/verse#license
and https://creativecommons.org/licenses/by-sa/4.0/ . Preserve attribution.
"""


def attribution(code):
    if is_local(code):
        return (
            "Local CT derivative. Contains sensitive geometry and source coordinates.\n"
            "Keep private. Apply the input owner's access and distribution terms.\n"
        )
    return README[README.index("VerSe 2020") :]


def bundle(engine, doc):
    clean_document(doc)
    p = doc["project"]
    index = doc["index"]
    result = report(engine, **doc)
    rows = result["traces"][index]
    w = engine.seek(p, index, doc["tick"])
    observation = sensor(w)
    arrays = BytesIO()
    np.savez_compressed(arrays, **state_arrays(w))
    files = {
        "project.json": data(doc),
        "report.json": data(result),
        "commands.csv": write_tape([r["request"] for r in rows[1:]]).encode(),
        "trace.csv": table(rows),
        "frame.json": data(observation["info"]),
        "state.npz": arrays.getvalue(),
        "README.txt": (README.split("VerSe 2020")[0] + attribution(p["case"])).encode(),
        **{k + ".png": b64decode(observation[k]) for k in CHANNELS},
    }
    meta = dict(
        format=FORMAT,
        version=VERSION,
        case=w.bone.meta["case"],
        asset=p["asset"],
        digest=p["paths"][index]["digest"],
        tick=w.k,
        sha256={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    out = BytesIO()
    with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=2) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("manifest.json", data(meta))
    return out.getvalue()


def verify_bundle(blob):
    """Validate structure and contents without extracting any files to disk."""
    try:
        check(len(blob) <= 128 * 1024 * 1024)
        with ZipFile(BytesIO(blob)) as z:
            check(
                set(z.namelist()) == FILES | {"manifest.json"}
                and len(z.namelist()) == len(FILES) + 1
            )
            check(sum(i.file_size for i in z.infolist()) <= 160 * 1024 * 1024)
            meta = json.loads(z.read("manifest.json"))
            check(meta["format"] == FORMAT and set(meta["sha256"]) == FILES)
            for name, value in meta["sha256"].items():
                check(sha256(z.read(name)).hexdigest() == value)
            doc = clean_document(json.loads(z.read("project.json")))
            check(
                meta["digest"] == doc["project"]["paths"][doc["index"]]["digest"]
                and meta["asset"] == doc["project"]["asset"]
                and meta["tick"] == doc["tick"]
            )
    except (BadZipFile, KeyError, RuntimeError, TypeError, OSError, IndexError) as exc:
        raise ValueError("Invalid frame bundle") from exc
    return True


def save_sequence(engine, doc, folder, ticks):
    """Export aligned channels at decision timestamps. Never synthesize missing ticks."""
    clean_document(doc)
    ticks = list(ticks)
    check(
        ticks
        and all(integer(k, 0, MAX_STEPS) for k in ticks)
        and ticks == sorted(set(ticks))
    )
    dest = Path(folder)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(mkdtemp(prefix=".sequence-", dir=dest.parent))
    try:
        p = doc["project"]
        idx = doc["index"]
        rows = engine.trace(p, idx)
        digest = p["paths"][idx]["digest"]
        (tmp / "project.json").write_bytes(data(doc))
        (tmp / "README.txt").write_text(
            README.split("State arrays")[0].replace("frame.json", "index.json")
            + "\nThe sequence stores one directory per channel. No state.npz is included.\n"
            + attribution(p["case"])
        )
        (tmp / "trace.csv").write_bytes(table(rows))
        (tmp / "report.json").write_bytes(data(report(engine, **doc)))
        (tmp / "commands.csv").write_text(write_tape([r["request"] for r in rows[1:]]))
        for k in CHANNELS:
            (tmp / k).mkdir()
        frames = []
        for tick in ticks:
            w = engine.seek(p, idx, tick)
            obs = sensor(w)
            hashes = {}
            filename = f"{tick:04d}.png"
            for k in CHANNELS:
                raw = b64decode(obs[k])
                (tmp / k / filename).write_bytes(raw)
                hashes[k] = sha256(raw).hexdigest()
            frames.append(
                dict(tick=tick, file=filename, info=obs["info"], sha256=hashes)
            )
        check(engine.trace(p, idx) == rows)
        (tmp / "index.json").write_bytes(
            data(
                dict(
                    format=SEQUENCE,
                    version=VERSION,
                    digest=digest,
                    engine=p["engine"],
                    case=p["case"],
                    decision_hz=10,
                    frames=frames,
                )
            )
        )
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
