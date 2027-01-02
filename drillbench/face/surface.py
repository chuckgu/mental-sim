"""Nearest points and rays on a triangle mesh, on the processor."""

import numpy as np

from ..kernels import wp

wp.config.quiet = True


@wp.kernel
def _near(
    mesh: wp.uint64,
    at: wp.array(dtype=wp.vec3),
    point: wp.array(dtype=wp.vec3),
    face: wp.array(dtype=int),
):
    i = wp.tid()
    hit = wp.mesh_query_point_no_sign(mesh, at[i], 1.0e4)
    face[i] = -1
    if hit.result:
        point[i] = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
        face[i] = hit.face


@wp.kernel
def _ray(
    mesh: wp.uint64,
    at: wp.array(dtype=wp.vec3),
    way: wp.array(dtype=wp.vec3),
    far: float,
    t: wp.array(dtype=float),
    face: wp.array(dtype=int),
):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh, at[i], way[i], far)
    t[i] = far
    face[i] = -1
    if hit.result:
        t[i] = hit.t
        face[i] = hit.face


def _vectors(a):
    return wp.array(
        np.asarray(a, np.float32).reshape(-1, 3), dtype=wp.vec3, device="cpu"
    )


class Surface:
    """A triangle mesh that answers where the nearest point is and what a ray meets."""

    def __init__(self, v, f):
        self.v, self.f = np.asarray(v, np.float32), np.asarray(f, np.int32)
        faces = wp.array(self.f.ravel(), dtype=int, device="cpu")
        self.mesh = wp.Mesh(points=_vectors(self.v), indices=faces)

    def _ask(self, kernel, n, given, kind):
        first = wp.zeros(n, dtype=kind, device="cpu")
        face = wp.zeros(n, dtype=int, device="cpu")
        wp.launch(kernel, n, inputs=[self.mesh.id, *given, first, face], device="cpu")
        return first.numpy(), face.numpy()

    def near(self, p):
        """The nearest point of the mesh to each of `p`, and the triangle it lies in."""
        p = _vectors(p)
        q, face = self._ask(_near, len(p), [p], wp.vec3)
        return q.astype(float), face

    def ray(self, p, way, far=1e4):
        """Distance to the first triangle along `way`; `far` and -1 if there is none."""
        p = np.asarray(p, float).reshape(-1, 3)
        way = np.broadcast_to(np.asarray(way, float), p.shape)
        t, face = self._ask(_ray, len(p), [_vectors(p), _vectors(way), far], float)
        return t.astype(float), face

    def weights(self, p, face):
        """Shares of the three corners at points `p` of the triangles `face`."""
        a, b, c = self.v[self.f[face]].astype(float).transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        k = np.maximum((n * n).sum(1), 1e-12)
        u = (np.cross(c - b, p - b) * n).sum(1) / k
        v = (np.cross(a - c, p - c) * n).sum(1) / k
        w = np.clip(np.c_[u, v, 1 - u - v], 0, 1)
        return w / w.sum(1, keepdims=True)
