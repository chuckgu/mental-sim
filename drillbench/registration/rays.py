"""Line integrals through a volume, for many poses at once. Runs on a GPU or a CPU."""

from functools import lru_cache

import numpy as np

from ..kernels import wp

wp.config.quiet = True


@lru_cache(maxsize=None)
def device():
    return "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.func
def voxel(volume: wp.array3d(dtype=wp.float32), p: wp.vec3):
    """Value between the eight voxels around an index that lies inside."""
    i = wp.min(int(p[0]), volume.shape[0] - 2)
    j = wp.min(int(p[1]), volume.shape[1] - 2)
    k = wp.min(int(p[2]), volume.shape[2] - 2)
    a, b, c = p[0] - float(i), p[1] - float(j), p[2] - float(k)
    low = wp.lerp(
        wp.lerp(volume[i, j, k], volume[i, j, k + 1], c),
        wp.lerp(volume[i, j + 1, k], volume[i, j + 1, k + 1], c),
        b,
    )
    high = wp.lerp(
        wp.lerp(volume[i + 1, j, k], volume[i + 1, j, k + 1], c),
        wp.lerp(volume[i + 1, j + 1, k], volume[i + 1, j + 1, k + 1], c),
        b,
    )
    return wp.lerp(low, high, a)


@wp.kernel
def trace(
    volume: wp.array3d(dtype=wp.float32),
    to_index: wp.array(dtype=wp.mat44),
    source: wp.vec3,
    corner: wp.vec3,
    u: wp.vec3,
    v: wp.vec3,
    step: wp.float32,
    out: wp.array3d(dtype=wp.float32),
):
    """Integral of the volume along the ray to one pixel, in values times mm."""
    n, row, column = wp.tid()
    way = corner + float(column) * u + float(row) * v - source
    s = wp.transform_point(to_index[n], source)
    d = wp.transform_vector(to_index[n], way)
    start, end = 0.0, 1.0
    for a in range(3):
        high = float(volume.shape[a]) - 1.0
        if wp.abs(d[a]) < 1.0e-9:
            if s[a] < 0.0 or s[a] > high:
                end = -1.0
        else:
            one, two = -s[a] / d[a], (high - s[a]) / d[a]
            start = wp.max(start, wp.min(one, two))
            end = wp.min(end, wp.max(one, two))
    if end <= start:
        out[n, row, column] = 0.0
        return
    length = wp.length(way) * (end - start)
    count = wp.max(1, int(wp.ceil(length / step)))
    share = (end - start) / float(count)
    total = float(0.0)
    zero = wp.vec3(0.0, 0.0, 0.0)
    for k in range(count):
        p = s + d * (start + (float(k) + 0.5) * share)
        total += voxel(volume, wp.max(p, zero))
    out[n, row, column] = total * length / float(count)


@wp.kernel
def compare(
    made: wp.array3d(dtype=wp.float32),
    real: wp.array2d(dtype=wp.vec2),
    weight: wp.float32,
    least: wp.float32,
    out: wp.array2d(dtype=wp.float32),
):
    """Edges that one row of the made picture shares with the real one.

    An edge counts if it points the same way in both: the smaller of the two slopes,
    times the squared cosine between them. Edges of the real picture that are weaker
    than `least` are left out.
    """
    n, line = wp.tid()
    row = line + 1
    total = float(0.0)
    for c in range(1, made.shape[2] - 1):
        g = (
            0.5
            * weight
            * wp.vec2(
                made[n, row, c + 1] - made[n, row, c - 1],
                made[n, row + 1, c] - made[n, row - 1, c],
            )
        )
        f = real[row, c]
        a, b = wp.length(g), wp.length(f)
        if a < 1.0e-4 or b < least:
            continue
        agree = wp.dot(g, f) / (a * b)
        if agree > 0.0:
            total += agree * agree * wp.min(a, b)
    out[n, line] = total


class Volume:
    """A volume on the device, with the map from millimetres to its indices.

    `blur_mm` is the sigma of what it makes of a sharp edge.
    """

    def __init__(self, values, to_index, blur_mm=0.0):
        self.to_index, self.blur_mm = np.asarray(to_index, float), float(blur_mm)
        self.values = wp.array(
            np.ascontiguousarray(values, np.float32), device=device()
        )

    def pictures(self, view, moves=None, step_mm=1.0):
        """One picture for each move (4x4) of the volume. Stays on the device."""
        moves = np.eye(4)[None] if moves is None else np.asarray(moves)
        places = self.to_index @ np.linalg.inv(moves)
        out = wp.empty((len(moves), view.rows, view.columns), float, device=device())
        wp.launch(
            trace,
            out.shape,
            [
                self.values,
                wp.array(places.astype(np.float32), wp.mat44, device=device()),
                *(wp.vec3(*map(float, a)) for a in view_vectors(view)),
                float(step_mm),
                out,
            ],
            device=device(),
        )
        return out


def view_vectors(view):
    return view.source, view.corner, view.u, view.v


def slopes(picture):
    """Change of a picture per pixel, along its columns and its rows."""
    down, along = np.gradient(picture)
    return np.stack([along, down], axis=-1).astype(np.float32)


def shared(made, real, weight, least):
    """How much edge each of the made pictures shares with the real one."""
    n, rows, _ = made.shape
    out = wp.empty((n, rows - 2), float, device=device())
    wp.launch(
        compare,
        out.shape,
        [made, real, float(weight), float(least), out],
        device=device(),
    )
    return out.numpy().astype(float).sum(axis=1)
