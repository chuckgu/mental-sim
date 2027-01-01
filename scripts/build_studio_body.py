"""Make the body of the first page from BodyParts3D.

The archive has the skin and every bone of one adult in one frame, in mm: x to the
left of the person, y to the back, z up. The skin there is a shell with an inner face.
Here it becomes one closed surface seen from outside, smooth at the groin as on a
mannequin. Each vertex gets its normal and how open it is to light from around it, so
that the page needs no shadows of its own. The lumbar vertebrae keep their full detail,
because the page moves close.

  FROM=https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST
  curl -O $FROM/isa_BP3D_4.0_obj_99.zip -O $FROM/isa_element_parts.txt
  pip install trimesh fast-simplification scipy scikit-image warp-lang
  python -m scripts.build_studio_body FOLDER --out assets/body/body.bin

It takes half a minute with a GPU and more than eight minutes without. The file is a
length, a JSON header and the arrays that the header lists. The page reads it with
`web/studio/home/body.js`.
"""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile

import fast_simplification
import numpy as np
import scipy.sparse
from scipy.sparse.linalg import spsolve
from skimage.measure import marching_cubes
import trimesh
import warp as wp

ARCHIVE = "isa_BP3D_4.0_obj_99.zip"
PARTS = "isa_element_parts.txt"
ARCHIVE_SHA256 = "ac7d9ab0b3d75b4c75445f0f39e3782f309bbb321d2191f449773107ae504793"
SKIN, BONES = "FJ2810", "FMA5018"
MORE = "sternum", "xiphoid", "intervertebral disk", "costal cartilage"
LUMBAR = ("first", "second", "third", "fourth", "fifth")
CLOSE = {f"{n} lumbar vertebra" for n in LUMBAR}
RAYS = 96
STEP = 2.0  # mm between the nodes that the skin is wrapped on
SCALE = 0.05  # mm per unit of a stored position
MIDDLE = np.array([0.0, -60.0, 780.0])  # mm in the archive, the origin of the page
MARK = dict(lumbar=1, disc=16, cartilage=32)  # of a bone, added up
CREDIT = (
    "BodyParts3D, © The Database Center for Life Science licensed under "
    "CC Attribution 4.0 International. Closed, smoothed and reduced by Mental Sim."
)


class Atlas:
    def __init__(self, folder):
        path = folder / ARCHIVE
        if sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Another version of the archive")
        self.zip = zipfile.ZipFile(path)
        self.path = {Path(n).stem: n for n in self.zip.namelist() if n.endswith(".obj")}
        self.parts, self.names = defaultdict(set), {}
        for line in (folder / PARTS).read_text().splitlines()[1:]:
            concept, name, file = line.split("\t")
            self.parts[concept].add(file)
            self.names.setdefault(file, set()).add(name.lower())

    def read(self, file):
        points, faces, title = [], [], ""
        for line in self.zip.read(self.path[file]).decode("utf-8").splitlines():
            if line.startswith("v "):
                points.append(line.split()[1:4])
            elif line.startswith("f "):
                faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
            elif line.startswith("# English name"):
                title = line.split(": ", 1)[1].lower()
        mesh = trimesh.Trimesh(np.array(points, float), np.array(faces), process=True)
        return title, mesh

    def bones(self):
        wanted = set(self.parts[BONES])
        wanted |= {
            f for f, n in self.names.items() if any(k in x for x in n for k in MORE)
        }
        found = {}
        for file in sorted(wanted):
            title, mesh = self.read(file)
            key = title, tuple(mesh.bounds.round(1).ravel())
            found.setdefault(key, (title, mesh))  # some are listed twice
        return list(found.values())


@wp.kernel
def openness(
    mesh: wp.uint64,
    at: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    far: float,
    free: wp.array(dtype=float),
):
    i = wp.tid()
    n = normal[i]
    side = wp.normalize(wp.cross(n, wp.vec3(0.31, 0.87, 0.38)))
    up = wp.cross(n, side)
    seed = wp.rand_init(7, i)
    turn = wp.randf(seed) * 6.2831853
    total = float(0.0)
    for k in range(RAYS):
        # Evenly spread over the hemisphere, more of them towards the normal.
        r2 = (float(k) + 0.5) / float(RAYS)
        r = wp.sqrt(r2)
        a = turn + 2.3999632 * float(k)
        ray = r * wp.cos(a) * side + r * wp.sin(a) * up + wp.sqrt(1.0 - r2) * n
        hit = wp.mesh_query_ray(mesh, at[i] + 0.4 * n, ray, far)
        if hit.result:
            total += wp.min(1.0, hit.t / far)
        else:
            total += 1.0
    free[i] = total / float(RAYS)


@wp.kernel
def nearest(
    mesh: wp.uint64,
    low: wp.vec3,
    shape: wp.vec3i,
    gap: wp.array(dtype=float),
):
    """Signed distance from every node to the mesh, negative where it lies around it."""
    i = wp.tid()
    k = i % shape[2]
    j = (i // shape[2]) % shape[1]
    at = low + STEP * wp.vec3(float(i // (shape[1] * shape[2])), float(j), float(k))
    hit = wp.mesh_query_point_sign_winding_number(mesh, at, 1.0e4)
    there = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
    gap[i] = hit.sign * wp.length(at - there)


def on_warp(mesh, **how):
    return wp.Mesh(
        points=wp.array(mesh.vertices.astype(np.float32), dtype=wp.vec3),
        indices=wp.array(mesh.faces.astype(np.int32).ravel(), dtype=int),
        **how,
    )


def light(points, normals, blocker, far):
    mesh, free = on_warp(blocker), wp.zeros(len(points), dtype=float)
    given = [wp.array(a.astype(np.float32), dtype=wp.vec3) for a in (points, normals)]
    wp.launch(openness, len(points), inputs=[mesh.id, *given, far], outputs=[free])
    return free.numpy()


def outside(shell):
    """One closed surface. From the inner face of the skin hardly any light gets away.

    What is left of the outer face is open at the eyes, the mouth and in deep folds. The
    winding number says which side is which there.
    """
    free = light(shell.triangles_center, shell.face_normals, shell, 2500.0)
    outer = on_warp(
        shell.submesh([np.flatnonzero(free > 0.12)], append=True),
        support_winding_number=True,
    )
    low = shell.bounds[0] - 4 * STEP
    shape = [int(n) for n in np.ceil((shell.bounds[1] - low) / STEP + 4)]
    gap = wp.zeros(int(np.prod(shape)), dtype=float)
    given = [outer.id, wp.vec3(*low), wp.vec3i(*shape)]
    wp.launch(nearest, gap.size, inputs=given, outputs=[gap])
    points, faces, _, _ = marching_cubes(gap.numpy().reshape(shape), 0.0)
    skin = trimesh.Trimesh(points * STEP + low, faces, process=True)
    return max(skin.split(), key=lambda m: len(m.faces))


def reduce(mesh, triangles):
    if len(mesh.faces) <= triangles:
        return mesh
    share = 1.0 - triangles / len(mesh.faces)
    points, faces = fast_simplification.simplify(
        mesh.vertices.astype(np.float32), mesh.faces, share
    )
    return trimesh.Trimesh(points, faces, process=True)


def smooth_groin(skin):
    """The smoothest surface that meets the skin around the place without a crease."""
    x, y, z = skin.vertices.T
    inner = (np.abs(x) < 40.0) & (684.0 < z) & (z < 812.0) & (y < -112.0)
    i, edge = np.flatnonzero(inner), np.flatnonzero(~inner)
    step = trimesh.smoothing.laplacian_calculation(skin)  # mean of the neighbours
    bend = (step - scipy.sparse.identity(len(x))).tocsr()
    stiff = (bend.T @ bend).tocsr()
    pull = -stiff[i][:, edge] @ skin.vertices[edge]
    skin.vertices[i] = spsolve(stiff[i][:, i].tocsc(), pull)


def finished(mesh, blocker, far, regions):
    normals = mesh.vertex_normals.copy()
    flat = np.linalg.norm(normals, axis=1) < 0.5  # on both sides of a closed fold
    normals[flat] = [0.0, 0.0, 1.0]
    free = light(mesh.vertices, normals, blocker, far)
    return dict(
        at=np.round((mesh.vertices - MIDDLE) / SCALE).astype(np.int16),
        normal=np.round(normals * 127).astype(np.int8),
        open=np.round(free * 255).astype(np.uint8),
        region=regions.astype(np.uint8),
        face=mesh.faces.astype(np.uint32),
    )


def face_weight(points):
    """255 in the middle of the face, 0 on the scalp, the ears and the neck."""
    x, y, z = points.T
    middle = np.hypot(x / 62.0, (z - 1508.0) / 88.0)
    return np.clip((1.0 - middle) * 4.0, 0.0, 1.0) * np.clip((-105.0 - y) / 25.0, 0, 1)


def build(folder):
    atlas = Atlas(folder)
    _, shell = atlas.read(SKIN)
    skin = reduce(outside(shell), 60_000)
    trimesh.smoothing.filter_taubin(skin, iterations=6)
    smooth_groin(skin)
    bones = atlas.bones()
    lumbar = [m.bounds for t, m in bones if t in CLOSE]
    low, high = min(b[0][2] for b in lumbar), max(b[1][2] for b in lumbar)
    pieces, marks = [], []
    for title, mesh in bones:
        disc, gristle = "disk" in title, "cartilage" in title
        close = title in CLOSE or (disc and low < mesh.centroid[2] < high)
        if disc:
            mesh = reduce(mesh, 3000 if close else 400)
        elif close:
            mesh = mesh.subdivide_loop(1)
            trimesh.smoothing.filter_taubin(mesh, iterations=4)
        else:
            mesh = reduce(mesh, max(160, int(0.22 * len(mesh.faces))))
        mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        pieces.append(mesh)
        is_a = dict(lumbar=close, disc=disc, cartilage=gristle)
        mark = sum(MARK[k] for k, yes in is_a.items() if yes)
        marks.append(np.full(len(mesh.vertices), mark))
    frame = trimesh.util.concatenate(pieces)
    l4 = next(m for t, m in bones if t == "fourth lumbar vertebra")
    face = skin.vertices[face_weight(skin.vertices) > 0.99]
    return dict(
        # Where a label points to and the camera goes, mm in the archive.
        regions=dict(
            lumbar=l4.centroid.round(1).tolist(), face=face.mean(0).round(1).tolist()
        ),
        parts=dict(
            skin=finished(skin, skin, 260.0, 255 * face_weight(skin.vertices)),
            bones=finished(frame, frame, 90.0, np.concatenate(marks)),
        ),
    )


def pack(body):
    head = dict(format="mental-sim.body/1", scale_mm=SCALE, middle=list(MIDDLE))
    head.update(credit=CREDIT, regions=body["regions"], parts={})
    blobs, at = [], 0
    for name, arrays in body["parts"].items():
        head["parts"][name] = {}
        for key, a in arrays.items():
            blob = a.tobytes()
            blob += bytes(-len(blob) % 4)
            head["parts"][name][key] = dict(type=a.dtype.name, at=at, n=int(a.size))
            blobs.append(blob)
            at += len(blob)
    text = json.dumps(head, separators=(",", ":"), ensure_ascii=False).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<I", len(text)) + text + b"".join(blobs)


def main():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("folder", type=Path, help="with the two files of the archive")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    wp.config.quiet = True
    body = build(args.folder)
    args.out.write_bytes(pack(body))
    print(body["regions"])
    for name, a in body["parts"].items():
        print(name, len(a["at"]), "points", len(a["face"]), "triangles")
    print(args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
