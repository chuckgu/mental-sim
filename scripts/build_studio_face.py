"""Make the faces that the page /face shows: several people with the same anatomy.

  python -m scripts.build_studio_face --out assets/face/face.bin

The file is a length, a JSON header and the arrays that the header lists. The page reads
it with `web/studio/face/view.js`. Positions are in units of 0.01 mm, x to the left of
the person, y to the back and z up, from the top of the head.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import struct

import numpy as np
import trimesh

from drillbench.face import anatomy
from drillbench.face.model import Atlas, Person, within
from drillbench.face.shapes import ASSETS, SHUT, UNIT
from scripts.build_studio_body import light

FORMAT = "mental-sim.face/1"
CREDIT = (
    "Skull, cartilage and eyes: BodyParts3D, © The Database Center for Life Science "
    "licensed under CC Attribution 4.0 International, reduced and bent by Mental Sim. "
    "Faces: MakeHuman, CC0."
)
# Made-up people. Each differs from the mean in shape; the layers keep their thickness.
PEOPLE = (
    dict(id="a", name=("얼굴 1", "Face 1"), female=1, age=0.22, mix=(0, 1, 0)),
    dict(
        id="b", name=("얼굴 2", "Face 2"), female=0, age=0.35, mix=(0, 1, 0), muscle=0.2
    ),
    dict(
        id="c",
        name=("얼굴 3", "Face 3"),
        female=1,
        age=0.72,
        mix=(0, 0, 1),
        more=SHUT | {"nose-hump": 0.3},
    ),
    dict(id="d", name=("얼굴 4", "Face 4"), female=0, age=0.25, mix=(1, 0, 0)),
)
# Places that can be chosen by name: seen from in front or from the left.
PLACES = (
    ("cheek", ("볼", "Cheek"), ("f", 37, -147)),
    ("cheekbone", ("광대", "Cheekbone"), ("f", 46, -127)),
    ("under-eye", ("눈 밑", "Under the eye"), ("f", 29, -118)),
    ("nose-wing", ("콧방울 옆", "Beside the nose"), ("f", 21, -148)),
    ("nose", ("콧등", "Bridge of the nose"), ("f", 0, -120)),
    ("fold", ("팔자주름", "Nasolabial fold"), ("f", 27, -160)),
    ("lip", ("윗입술", "Upper lip"), ("f", 9, -160)),
    ("chin", ("턱끝", "Chin"), ("f", 0, -198)),
    ("jaw", ("턱선 앞쪽", "Front of the jaw"), ("s", -101, -199)),
    ("masseter", ("깨물근 위", "Over the masseter"), ("s", -84, -160)),
    ("temple", ("관자", "Temple"), ("s", -98, -95)),
    ("glabella", ("미간", "Between the brows"), ("f", 0, -90)),
    ("forehead", ("이마", "Forehead"), ("f", 24, -62)),
)
SIDES = 10  # of a vessel
# The red of the lips, seen from in front of the mean face.
LIPS = (
    *((23.5, -172.6), (17, -168), (9, -164.2), (4, -163.2), (0, -164.6)),
    *((-4, -163.2), (-9, -164.2), (-17, -168), (-23.5, -172.6)),
    *((-18, -179), (-9, -183.4), (0, -184.4), (9, -183.4), (18, -179)),
)


def tube(n):
    """Triangles of a tube of `n` rings, open at the ends."""
    i, j = (
        x.ravel()
        for x in np.meshgrid(np.arange(n - 1), np.arange(SIDES), indexing="ij")
    )
    k = (j + 1) % SIDES
    a, b, c, d = i * SIDES + j, i * SIDES + k, (i + 1) * SIDES + k, (i + 1) * SIDES + j
    return np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def rings(p, r):
    along = np.gradient(p, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    a = np.cross(along, [0.3, 0.2, 0.93])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(along, a)
    w = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
    ring = np.cos(w)[:, None, None] * a + np.sin(w)[:, None, None] * b
    return (p + r[:, None] * ring).transpose(1, 0, 2).reshape(-1, 3)


def openness(v, f, blockers, far):
    """How much light from around reaches each vertex, 0 to 255."""
    mesh = trimesh.Trimesh(v, f, process=False)
    n = np.array(mesh.vertex_normals)
    w, g = blockers
    return np.round(
        255 * light(v, n, trimesh.Trimesh(w, g, process=False), far)
    ).astype(np.uint8)


class Pack:
    """Arrays one after another, each on a boundary of four bytes."""

    def __init__(self):
        self.bytes = b""

    def add(self, a):
        a = np.ascontiguousarray(a)
        at = len(self.bytes)
        self.bytes += a.tobytes() + b"\0" * (-a.nbytes % 4)
        return dict(type=str(a.dtype), at=at, n=int(a.size))


def places(v):
    """Whole units of 0.01 mm. What lies deeper than 327 mm is far under the picture."""
    most = np.iinfo(np.int16).max
    return np.round(np.clip(v / UNIT, -most, most)).astype(np.int16)


def build(people=PEOPLE):
    atlas = Atlas()
    pack = Pack()
    structures, faces, grain, n, m = [], [], [], 0, 0
    for s in atlas.structures:
        tri = s.faces if s.faces is not None else tube(len(s.face))
        count = len(s.face) * (1 if s.faces is not None else SIDES)
        structures.append(
            dict(
                name=s.name,
                ko=anatomy.KOREAN[s.name],
                side=s.side,
                group=s.group,
                points=[n, n + count],
                triangles=[m, m + len(tri)],
            )
        )
        if s.radius is not None:
            structures[-1]["mm"] = [
                round(2 * float(r), 2) for r in (s.radius[0], s.radius[-1])
            ]
        faces.append(tri + n)
        g = s.grain if s.grain is not None else np.zeros(count)
        g = (g - g.min()) / max(np.ptp(g), 1e-9)
        grain.append(np.round(255 * g).astype(np.uint8))
        n, m = n + count, m + len(tri)
    names = list(atlas.skull.parts)
    hard = [atlas.skull.parts[k] for k in names]
    start = np.cumsum([0] + [len(v) for v, _ in hard])
    kinds = {"bone": 0, "cartilage": 1, "eye": 2}
    most = max(n, start[-1], len(atlas.v))
    if most > 65535:
        raise ValueError(f"{most} points do not fit in 16 bits")
    body_faces = np.concatenate(faces)
    hard_faces = np.concatenate([f + a for (_, f), a in zip(hard, start)])
    front = atlas.v[:, 1] < -100
    lips = within(atlas.v[:, 0], atlas.v[:, 2] - atlas.top, np.array(LIPS, float))
    lips = atlas.smooth((front & lips).astype(float), 3)
    head = dict(
        format=FORMAT,
        credit=CREDIT,
        unit_mm=UNIT,
        structures=structures,
        shared=dict(
            skin=pack.add(atlas.faces.astype(np.uint16)),
            bodies=pack.add(body_faces.astype(np.uint16)),
            grain=pack.add(np.concatenate(grain)),
            hard=pack.add(hard_faces.astype(np.uint16)),
            kind=pack.add(
                np.concatenate(
                    [
                        np.full(len(v), kinds[atlas.skull.kind(k)] + 3 * ("tooth" in k))
                        for k, (v, _) in zip(names, hard)
                    ]
                ).astype(np.uint8)
            ),
            skin_mm=pack.add(np.round(atlas.skin_mm / UNIT).astype(np.uint16)),
            epidermis_um=pack.add(np.round(atlas.epidermis_um).astype(np.uint8)),
            lips=pack.add(np.round(255 * np.clip(lips, 0, 1)).astype(np.uint8)),
        ),
        places=[],
        people=[],
    )
    for key, name, (side, a, z) in PLACES:
        _, h, w = atlas.spot(side, a, z)
        head["places"].append(
            dict(
                id=key,
                name=name,
                corners=atlas.faces[h].tolist(),
                share=np.round(w, 4).tolist(),
            )
        )
    for given in people:
        given = dict(given)
        key, name = given.pop("id"), given.pop("name")
        p = Person(atlas, **given)
        zero = np.array([0, 0, p.top])
        bodies = []
        for s in atlas.structures:
            at, _ = p.points(s)
            bodies.append(at if s.faces is not None else rings(at, s.radius))
        bodies = np.concatenate(bodies)
        bones = np.concatenate([p.parts[k] for k in names])
        inside = np.r_[bodies, bones], np.r_[body_faces, hard_faces + len(bodies)]
        head["people"].append(
            dict(
                id=key,
                name=name,
                shape=given,
                skin=pack.add(places(p.v - zero)),
                skin_open=pack.add(openness(p.v, p.faces, (p.v, p.faces), 60.0)),
                down=pack.add(np.round(127 * p.down).astype(np.int8)),
                smas_mm=pack.add(np.round(p.smas_mm / UNIT).astype(np.uint16)),
                hard_mm=pack.add(np.round(p.hard_mm / UNIT).astype(np.uint16)),
                bodies=pack.add(places(bodies - zero)),
                bodies_open=pack.add(openness(bodies, body_faces, inside, 25.0)),
                hard=pack.add(places(bones - zero)),
                hard_open=pack.add(openness(bones, hard_faces, inside, 25.0)),
            )
        )
    text = json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<I", len(text)) + text + pack.bytes


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ASSETS / "face.bin")
    out = parser.parse_args().out
    data = build()
    out.write_bytes(data)
    print(f"{out}: {len(data) / 1e6:.1f} MB")
