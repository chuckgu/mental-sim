"""Bone wax in the endoscope picture, on cut bone and on the head of the burr.

A second pass over the painted scene. Tasks without wax never run it, so their
pictures stay as they were. Colour and gloss are assumptions, and nothing here
says where a source lies or whether the film is tight.
"""

import numpy as np

from ..engine import wp
from ..scope.optics import CAM, FOCAL, K, SIZE
from .burr import FLUTED
from .facies import BONE, TURNING, _lit
from .lamina import TOP
from .struts import _ramp

wp.set_module_options({"enable_backward": False, "max_unroll": 0})

WAX = wp.vec3(0.99, 0.94, 0.80)
HIDES_MM = 0.08  # of film, and the bone below no longer shows


@wp.kernel
def _coat(
    mesh: wp.uint64,
    indices: wp.array(dtype=int),
    normals: wp.array(dtype=wp.vec3),
    eye: wp.vec3,
    right: wp.vec3,
    down: wp.vec3,
    front: wp.vec3,
    focal: float,
    warp_k: float,
    width: int,
    kind: wp.array(dtype=int),
    film: wp.array(dtype=float),
    top: wp.vec3,
    rgb: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if kind[i] == 0:
        return
    x = float(i % width) + 0.5 - 0.5 * float(width)
    y = float(i // width) + 0.5 - 0.5 * float(width)
    r2 = 4.0 * (x * x + y * y) / float(width * width)
    d = wp.normalize(front + (right * x + down * y) * ((1.0 + warp_k * r2) / focal))
    hit = wp.mesh_query_ray(mesh, eye, d, 140.0)
    if not hit.result:
        return
    q = hit.face * 3
    a, b, c = indices[q], indices[q + 1], indices[q + 2]
    w = 1.0 - hit.u - hit.v
    share = float(1.0)
    if kind[i] == 1:
        share = _ramp(0.0, HIDES_MM, film[a] * hit.u + film[b] * hit.v + film[c] * w)
        if share <= 0.0:
            return
    n = wp.normalize(normals[a] * hit.u + normals[b] * hit.v + normals[c] * w)
    if wp.dot(n, d) > 0.0:
        n = -n
    p = eye + d * hit.t
    s = p - top
    seed = wp.rand_init(77)
    # Smeared by a round head: soft ridges, no grain.
    u = wp.noise(seed, s * 1.6 + wp.vec3(0.0, 31.0, 0.0))
    v = wp.noise(seed, s * 1.6 + wp.vec3(31.0, 0.0, 9.0))
    n = wp.normalize(n + 0.22 * wp.vec3(u, v, 0.5 * (u - v)))
    lit = _lit(mesh, eye, right, down, front, p, d, n, WAX, 0.24, i)
    rgb[i] = rgb[i] * (1.0 - share) + lit * share


def glaze(rgb, tags, buffers, device, *, film, coated):
    """`film` is the thickness in mm at the first vertices of the scene, the bone."""
    v, f, n, _ = buffers
    kind = np.isin(tags, BONE).astype(np.int32)
    if coated:
        kind[np.isin(tags, (TURNING, FLUTED))] = 2
    cover = np.zeros(len(v), np.float32)
    cover[: len(film)] = film
    with wp.ScopedDevice(device):
        tri = wp.array(f.ravel(), dtype=int)
        mesh = wp.Mesh(points=wp.array(v, dtype=wp.vec3), indices=tri)
        out = wp.array(rgb.reshape(-1, 3), dtype=wp.vec3)
        wp.launch(
            _coat,
            dim=SIZE * SIZE,
            inputs=[
                mesh.id,
                tri,
                wp.array(n, dtype=wp.vec3),
                wp.vec3(*CAM.origin),
                *(wp.vec3(*a) for a in CAM.axes),
                float(FOCAL),
                K,
                SIZE,
                wp.array(kind.ravel(), dtype=int),
                wp.array(cover, dtype=float),
                wp.vec3(*TOP),
                out,
            ],
            record_tape=False,
        )
        return out.numpy().reshape(SIZE, SIZE, 3).copy()
