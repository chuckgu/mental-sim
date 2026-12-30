"""Spatial transmission observation for l4-bleed/2. No depth or tissue labels."""

import base64
import zlib

import numpy as np

from .blood_optics import beer
from .turbidity import ROI, WIDTH

N = 36
BLOCK = WIDTH // N
VIEW_SHAPE = (N, N, 3)
BYTES = N * N * 3
COUNTS = ROI.reshape(N, BLOCK, N, BLOCK).sum(axis=(1, 3))
COUNTS.flags.writeable = False


def _image(pixels):
    return np.frombuffer(pixels, dtype=np.uint8).reshape(VIEW_SHAPE)


def combine(tau, length):
    """Reduce the same Q=2 rays as the field mean, after Beer attenuation."""
    if (
        tau.shape != (*ROI.shape, 2)
        or length.shape != ROI.shape
        or not np.isfinite(tau).all()
        or not np.isfinite(length).all()
        or np.any(tau < 0.0)
        or np.any(length < 0.0)
    ):
        raise ValueError("Invalid aperture paths")
    rays = np.zeros((*ROI.shape, 3), float)
    rays[ROI] = np.exp(-tau.sum(axis=2)[ROI, None]) * beer(length[ROI])
    sums = rays.reshape(N, BLOCK, N, BLOCK, 3).sum(axis=(1, 3))
    rgb = sums / np.maximum(1, COUNTS)[:, :, None]
    return _image(np.rint(rgb * 255.0).astype(np.uint8).tobytes())


def _check(view):
    if (
        not isinstance(view, np.ndarray)
        or view.shape != VIEW_SHAPE
        or view.dtype != np.uint8
    ):
        raise ValueError("Expected 36 x 36 x RGB byte observation")


def dark_fraction(view):
    """Pixel fraction, restricted to bins receiving central rays."""
    _check(view)
    return float(np.mean(view[..., 1][COUNTS > 0] < 128))


def pack(view):
    """Lossless text encoding for the local 10 Hz records only."""
    _check(view)
    return base64.b64encode(zlib.compress(view.tobytes(), level=1)).decode("ascii")


def unpack(value):
    if not isinstance(value, str) or len(value) > 2 * BYTES:
        raise ValueError("Invalid observation encoding")
    stream = zlib.decompressobj()
    try:
        payload = base64.b64decode(value, validate=True)
        data = stream.decompress(payload, BYTES + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError("Cannot recover view") from exc
    if len(data) != BYTES or not stream.eof or stream.unused_data:
        raise ValueError("Expected exactly one RGB view")
    return _image(data)
