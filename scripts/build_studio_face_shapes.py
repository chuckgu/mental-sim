"""Make the two sources of the face model small enough to keep.

`assets/face/shapes.npz` holds the head of MakeHuman's base mesh and the offsets that
turn it into different people. They are public domain (CC0) and come with the Anny
package.
`assets/face/skull.npz` holds the skull, the cartilage of the nose and the eyes of
BodyParts3D (CC BY 4.0), reduced.

  git clone https://github.com/naver/anny && git -C anny checkout 8f35dc2
  python -m scripts.build_studio_face_shapes anny/src/anny/data/mpfb2 BODYPARTS3D

The second folder is the one that `scripts/build_studio_body.py` explains.
"""

from argparse import ArgumentParser
import gzip
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from drillbench.face.shapes import ASSETS, GROUPS, UNIT, triangles
from drillbench.face.surface import Surface

TALL = 300.0  # mm kept below the top of the head
DETAIL = {
    "nose": "scale-depth scale-horiz scale-vert hump width2 flaring volume point-width",
    "chin": "width height prominent jaw-drop prognathism bones",
    "head": "scale-horiz scale-depth fat",
    "forehead": "scale-vert nubian",
    "mouth": "scale-horiz upperlip-volume lowerlip-volume philtrum-volume",
}
SIDED = {"cheek": "bones volume inner", "eyes": "scale height2"}


def base(folder):
    """Vertices and groups of quads of the base mesh, in mm."""
    points, groups, now = [], {}, None
    for line in (folder / "3dobjs/base.obj").read_text().splitlines():
        if line.startswith("v "):
            points.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            now = groups.setdefault(line.split()[1], [])
        elif line.startswith("f "):
            now.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    return turned(np.array(points)), groups


def turned(p):
    """From decimetres with y up and z to the front."""
    return np.c_[p[:, 0], -p[:, 2], p[:, 1]] * 100


def target(path, n):
    d = np.zeros((n, 3))
    with gzip.open(path, "rt") as f:
        for line in f:
            if line[:1].isdigit():
                i, *x = line.split()
                d[int(i)] += [float(a) for a in x]
    return turned(d)


def wanted(folder):
    macro = [
        f"{g}-{s}-{a}"
        for g in GROUPS
        for s in ("female", "male")
        for a in ("young", "old")
    ]
    macro += [
        f"universal-{s}-{a}-{m}muscle-{w}weight"
        for s in ("female", "male")
        for a in ("young", "old")
        for m in ("min", "average", "max")
        for w in ("min", "average", "max")
    ]
    out = {n: [folder / f"targets/macrodetails/{n}.target.gz"] for n in macro}
    for side in ("left", "right"):
        n = f"eye-{side}-closure"
        out[n] = [folder / f"targets/expression/units/asian/{n}.target.gz"]
    for part, names in DETAIL.items():
        for n in names.split():
            for way in ("incr", "decr"):
                out[f"{part}-{n}-{way}"] = [
                    folder / f"targets/{part}/{part}-{n}-{way}.target.gz"
                ]
    for part, names in SIDED.items():
        one = part.rstrip("s")
        for n in names.split():
            for way in ("incr", "decr"):
                files = [
                    folder / f"targets/{part}/{s}-{one}-{n}-{way}.target.gz"
                    for s in "lr"
                ]
                out[f"{one}-{n}-{way}"] = files
    return out


def outer(v, quads):
    """The quads that are seen from outside: not the mouth, nostrils or behind lids."""
    s = Surface(v, triangles(quads))
    c = v[s.f].mean(1)
    n = np.cross(v[s.f[:, 1]] - v[s.f[:, 0]], v[s.f[:, 2]] - v[s.f[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n *= np.sign(((c - v.mean(0)) * n).sum(1).mean())
    rng = np.random.default_rng(3)
    free = np.zeros(len(c))
    for _ in range(200):
        way = rng.normal(size=c.shape)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        way *= np.sign((way * n).sum(1))[:, None]
        free += s.ray(c + 0.02 * n, way, 800)[1] < 0
    keep = (free / 200).reshape(2, -1).max(0) > 0.05
    ends = np.sort(np.stack([quads, np.roll(quads, -1, 1)], -1).reshape(-1, 2), 1)
    owner = np.repeat(np.arange(len(quads)), 4)
    order = np.lexsort(ends.T)
    same = (ends[order][1:] == ends[order][:-1]).all(1)
    a, b = owner[order][1:][same], owner[order][:-1][same]
    ok = keep[a] & keep[b]
    joined = sp.coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), (len(quads),) * 2)
    label = sp.csgraph.connected_components(joined, False)[1]
    return keep & (label == np.bincount(label[keep]).argmax())


def shapes(folder):
    v, groups = base(folder)
    names = wanted(folder)
    offsets = {n: sum(target(f, len(v)) for f in files) for n, files in names.items()}
    # Chosen on the mean face, as the base mesh itself is nobody's.
    mean = v.copy()
    for sex in ("female", "male"):
        mean += 0.5 * offsets[f"universal-{sex}-young-averagemuscle-averageweight"]
        mean += sum(offsets[f"{g}-{sex}-young"] for g in GROUPS) / 6
    body = np.array([q for q in groups["body"] if len(q) == 4])
    top = mean[np.unique(body)][:, 2].max()
    body = body[mean[body][:, :, 2].mean(1) > top - TALL]
    used, back = np.unique(body, return_inverse=True)
    quads = back.reshape(body.shape)
    quads = quads[outer(mean[used], quads)]
    last, back = np.unique(quads, return_inverse=True)
    used, quads = used[last], back.reshape(quads.shape)
    eyes = [np.unique(sum(groups[f"helper-{s}-eye"], [])) for s in "lr"]
    middle = lambda p: np.array([p[i].mean(0) for i in eyes])
    d = np.array([offsets[n][used] for n in names])
    e = np.array([middle(offsets[n]) for n in names])
    scale = np.maximum(np.abs(d).max((1, 2)) / UNIT / 32000, 1.0)
    pack = lambda a: np.round(a / UNIT / scale[:, None, None]).astype(np.int16)
    np.savez_compressed(
        ASSETS / "shapes.npz",
        mean=np.round(v[used] / UNIT).astype(np.int32),
        quads=quads.astype(np.int32),
        eyes=np.round(middle(v) / UNIT).astype(np.int32),
        names=np.array(list(names)),
        offsets=pack(d),
        eye_offsets=pack(e),
        scale=scale.astype(np.float32),
    )
    print(f"{len(used)} vertices, {len(quads)} quads, {len(names)} offsets")


BONES = "bone", "maxilla", "mandible", "ethmoid", "vomer", "concha", "tooth"
SOFT = "nasal cartilage", "alar cartilage"
NOT = "hyoid", "phalanx", "vertebra", "disk", "palatine bone", "inferior nasal concha"
LOW, HIGH = 1380.0, 1700.0  # mm in the archive, the head


def skull(folder):
    """The bones of the head in one piece each, the cartilage of the nose, the eyes."""
    import fast_simplification

    from scripts.build_studio_body import Atlas

    atlas = Atlas(folder)
    found = {}
    for file in sorted(atlas.path):
        title, mesh = atlas.read(file)
        low, high = mesh.bounds[:, 2]
        if low < LOW or high > HIGH or any(w in title for w in NOT):
            continue
        hard = any(w in title for w in BONES)
        if (
            hard
            or any(w in title for w in SOFT)
            or title.endswith((" sclera", " cornea"))
        ):
            found.setdefault(title, mesh)
    out = {}
    for title, mesh in sorted(found.items()):
        v, f = mesh.vertices, mesh.faces
        face = any(w in title for w in ("maxilla", "mandible", "zygomatic", "nasal"))
        most = 1200 if "tooth" in title else 4200 if face else 2600
        if title.endswith((" sclera", " cornea")):
            most = 900
        if "frontal" in title or "temporal" in title:
            most = 4200
        if len(f) > most:
            v, f = fast_simplification.simplify(
                v.astype(np.float32), f, 1 - most / len(f)
            )
        out[title + "/v"] = np.round(np.asarray(v) / UNIT).astype(np.int32)
        out[title + "/f"] = np.asarray(f).astype(np.int32)
    np.savez_compressed(ASSETS / "skull.npz", **out)
    print(
        len(found),
        "parts,",
        sum(len(a) for k, a in out.items() if k.endswith("/f")),
        "triangles",
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mpfb2", type=Path)
    parser.add_argument("bodyparts3d", type=Path)
    given = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    shapes(given.mpfb2)
    skull(given.bodyparts3d)
