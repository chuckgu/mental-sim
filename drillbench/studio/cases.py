"""Local-only, geometry-checked NIfTI input. Never used by a public protocol."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import tempfile

import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass

from ..atlas.env import Lab
from ..atlas.geometry import outside
from ..atlas.scans import Bone, resample
from .fixtures import pair
from .rig import Rig, RigWorld, inspect_rig

FORMAT = "drillbench.local-ct/1"
TARGETS = (22, 23, 24)
ID = re.compile(r"local-[a-f0-9]{16}")
ROOT = "cases"


def is_local(code):
    return type(code) is str and bool(ID.fullmatch(code))


def folder(workspace, code):
    if workspace is None or not is_local(code):
        raise ValueError("Local CT requires its originating workspace")
    root = Path(workspace) / ROOT
    directory = root / code
    if root.is_symlink() or directory.is_symlink():
        raise ValueError("Linked case directories are unsupported")
    return directory


def case_ids(workspace):
    if workspace is None:
        return ()
    root = Path(workspace) / ROOT
    if not root.is_dir() or root.is_symlink():
        return ()
    return tuple(
        sorted(
            p.name
            for p in root.iterdir()
            if is_local(p.name)
            and p.is_dir()
            and not p.is_symlink()
            and (p / "fixture.json").is_file()
        )
    )


def asset_hash(directory, code):
    m = sha256()
    for fn in pair(code):
        path = directory / fn
        if path.is_symlink() or not path.is_file():
            raise ValueError("Local CT is incomplete")
        with path.open("rb") as f:
            for buf in iter(lambda: f.read(1024 * 1024), b""):
                m.update(buf)
    return m.hexdigest()


def describe(workspace, code):
    directory = folder(workspace, code)
    manifest = directory / "fixture.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Unknown local CT in this workspace")
    meta = json.loads(manifest.read_text())
    if (
        not isinstance(meta, dict)
        or meta.get("format") != FORMAT
        or meta.get("case") != code
        or meta.get("asset") != asset_hash(directory, code)
    ):
        raise ValueError("Local CT differs from its import manifest")
    return meta


def local_bone(workspace, code):
    describe(workspace, code)
    return Bone(code, assets=folder(workspace, code), cases=(code,))


def _image(path):
    path = Path(path)
    if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("Expected a single-file NIfTI .nii or .nii.gz")
    try:
        im = nib.load(path)
    except (
        nib.filebasedimages.ImageFileError,
        nib.spatialimages.HeaderDataError,
        EOFError,
    ) as exc:
        raise ValueError("Invalid NIfTI header") from exc
    if not isinstance(im, (nib.Nifti1Image, nib.Nifti2Image)) or len(im.shape) != 3:
        raise ValueError("Expected a 3D NIfTI volume")
    if (
        min(im.shape) < 3
        or math.prod(im.shape) > 256 * 1024**2
        or im.get_data_dtype().kind not in "uif"
    ):
        raise ValueError("Expected a scalar grid with at most 256 Mi voxels")
    if not np.isfinite(im.affine).all() or np.linalg.cond(im.affine[:3, :3]) > 100:
        raise ValueError("Degenerate NIfTI affine")
    if not any(int(im.header[k]) > 0 for k in ["qform_code", "sform_code"]):
        raise ValueError("An explicit spatial transform is required")
    if im.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("Input units must be millimetres")
    return im


def _volumes(ct_path, label_path, labels, assume_mm):
    if (
        len(labels) != 3
        or len(set(labels)) != 3
        or not all(type(i) is int and 0 < i <= 65535 for i in labels)
    ):
        raise ValueError("Supply three distinct positive label IDs for L3 L4 L5")
    ct, seg = _image(ct_path), _image(label_path)
    if ct.shape != seg.shape or not np.allclose(
        ct.affine, seg.affine, rtol=0, atol=1e-4
    ):
        raise ValueError("CT and labels must share shape and voxel-to-RAS affine")
    if (
        all(img.header.get_xyzt_units()[0] == "unknown" for img in (ct, seg))
        and not assume_mm
    ):
        raise ValueError(
            "Units missing from both inputs. Supply --assume-mm only for mm coordinates"
        )
    raw = np.asarray(seg.dataobj)
    if raw.dtype.kind == "f" and (
        not np.isfinite(raw).all() or not np.array_equal(raw, np.rint(raw))
    ):
        raise ValueError("Expected discrete, finite segmentation labels")
    mapped = np.zeros(raw.shape, dtype="u1")
    superior = []
    for source, target in zip(labels, TARGETS, strict=True):
        mask = raw == source
        if not mask.any():
            raise ValueError(f"Missing L{target - 19} label {source}")
        superior.append(
            float(nib.affines.apply_affine(seg.affine, center_of_mass(mask))[2])
        )
        mapped[mask] = target
    if not superior[0] > superior[1] > superior[2]:
        raise ValueError(
            "Expected L3, L4, L5 centres in decreasing RAS superior position"
        )
    hu = ct.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(hu).all():
        raise ValueError("Non-finite intensity")
    if hu.max() == hu.min():
        raise ValueError("Constant intensity volume")
    return seg, mapped, hu


def _code(im, labels, hu):
    # Derive identity from the grid actually supplied, independent of header text, names
    # and internal gzip metadata. The full processed asset hash also travels in a project.
    h = sha256(FORMAT.encode())
    for value, dtype in [
        (im.shape, "<i8"),
        (im.affine, "<f8"),
        (labels, "u1"),
        (hu, "<f4"),
    ]:
        h.update(np.ascontiguousarray(value, dtype=dtype))
    return "local-" + h.hexdigest()[:16]


def import_pair(workspace, ct, segmentation, *, labels=TARGETS, assume_mm=False):
    """Read locally, derive an L4 research fixture and publish only after preflight."""
    seg, mapped, hu = _volumes(ct, segmentation, labels, assume_mm)
    code = _code(seg, mapped, hu)
    directory = folder(workspace, code)
    if directory.exists():
        return describe(workspace, code)
    Path(workspace).mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.parent.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=directory.parent, prefix=".import-"
    ) as scratch:
        tmp = Path(scratch)
        meta = resample(code, tmp, seg, mapped, hu)
        if 23 in meta["clipped"]:
            raise ValueError("L4 extends outside the fixture crop")
        b = Bone(code, assets=tmp, cases=(code,))
        for target in TARGETS:
            if not np.any(b.labels == target):
                raise ValueError("Required vertebra outside the aligned fixture")
        v, f, n, k = outside(b)
        if (
            not np.isfinite(v).all()
            or not np.isfinite(n).all()
            or set(np.unique(k)) != set(TARGETS)
        ):
            raise ValueError("Invalid surface geometry")
        np.savez(tmp / (code + "_outer.npz"), v=v, f=f, n=n, k=k)
        lab = Lab(loader=lambda _: b)
        proof = inspect_rig(lab, code, Rig())
        if proof["status"] != "ok":
            raise ValueError("Default rig rejected: " + proof["reason"])
        w = RigWorld(lab, code, Rig())
        w.step("hold", lag=0, render=False)
        manifest = dict(
            format=FORMAT,
            case=code,
            asset=asset_hash(tmp, code),
            source_shape=list(seg.shape),
            spacing_mm=meta["spacing_mm"],
            sampled_thickness_mm=meta["sampled_thickness_mm"],
            fit_cost=meta["fit_cost"],
            clipped=meta["clipped"],
            goal_cells=int(b.goal.sum()),
            surface_faces=len(f),
            fixture_to_ras=meta["fixture_to_ras"],
            label_ids=list(labels),
            units="mm",
            eligibility="local-only",
            model="Synthetic L4 fixture. Soft tissues are procedural.",
        )
        (tmp / "fixture.json").write_text(
            json.dumps(manifest, allow_nan=False, indent=2) + "\n"
        )
        tmp.rename(directory)
    return manifest
