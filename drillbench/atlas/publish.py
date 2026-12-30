"""Export bounded display meshes only. NIfTI and private observations stay outside."""

import json
import shutil

import numpy as np
from scipy import ndimage as ndi

from ..spine.arm import TCP, build_model
from ..spine.export import arm_meshes, b64
from . import ASSETS, BASE, CASES, ROOT, WEB
from .geometry import SurfaceCache
from .scans import ZERO, Bone


def encode(data, shade=None):
    v, f, n, tags = data
    # Geometry indices may span more than 65535 vertices in a CT.
    if not np.all(np.abs(v) < 327):
        raise ValueError("Surface bounds")
    parts = []
    for tag in np.unique(tags):
        verts, faces = np.unique(f[tags == tag], return_inverse=True)
        entry = dict(
            tag=int(tag),
            v=b64(np.rint(v[verts] * 100), "<i2"),
            f=b64(faces, "<u4" if len(verts) > 65535 else "<u2"),
            large=len(verts) > 65535,
        )
        if shade is not None:
            entry["ao"] = b64(shade[verts], "u1")
            entry["normal"] = b64(np.rint(n[verts] * 127), "i1")
        parts.append(entry)
    return parts


def export_case(code, *, loader=Bone, folder=ROOT):
    b = loader(code)
    fixed = SurfaceCache(b).fixed
    field = (b.labels > 0).astype("f")
    ao = np.clip(
        1.22 - 0.88 * ndi.gaussian_filter(field, 4.0) - 0.38 * ndi.gaussian_filter(field, 10.0),
        0.31,
        1.0,
    )
    shade = np.rint(255 * ndi.map_coordinates(ao, (fixed[0] + ZERO).T, order=1))
    (folder / (code + ".json")).write_text(json.dumps(encode(fixed, shade), separators=(",", ":")))


def publish(rebuild=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    for f in WEB.iterdir():
        if f.is_file() and not f.name.startswith("."):
            shutil.copyfile(f, ROOT / f.name)
    for name in ("three.min.js", "THREE-LICENSE"):
        shutil.copyfile(BASE / "web/v3" / name, ROOT / name)
    shutil.copyfile(BASE / "assets/v3/ur5e/LICENSE", ROOT / "UR5e-LICENSE")
    shutil.copyfile(ASSETS / "verSe.json", ROOT / "hashes.json")
    for code in CASES:
        dst = ROOT / (code + ".json")
        if (
            rebuild
            or not dst.exists()
            or dst.stat().st_mtime < (ASSETS / (code + "_outer.npz")).stat().st_mtime
        ):
            export_case(code)
    world = dict(arm=arm_meshes(build_model()), tcp=TCP * 1000)
    (ROOT / "world.js").write_text(
        "const world=" + json.dumps(world, separators=(",", ":")) + ";\n"
    )
    data = {k: json.loads((ROOT / (k + ".json")).read_text()) for k in ("scans", "results")}
    (ROOT / "records.js").write_text(
        "const records=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    )


if __name__ == "__main__":
    publish(True)
