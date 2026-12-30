"""Transfer a CT-free mesh between incompatible Studio and Newton environments."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .indentation import Fixture, bricks, orient


def _spokes(n, m):
    """Consistent triangulation of extruded fans, including the ring seam."""
    result = []
    for j in range(n - 1):
        base = j * (m + 1)
        for i in range(m):
            a, b = sorted((base + i, base + (i + 1) % m))
            c = base + m
            d, e, f = (v + m + 1 for v in (a, b, c))
            result.extend(((a, b, c, f), (a, b, e, f), (a, d, e, f)))
    return result


def volume(tissue):
    p = tissue.rest.copy()
    fixed = tissue.fixed.copy()
    radius = float(tissue.props[0, 1])
    if not np.all(tissue.props[:, 1] == radius):
        raise ValueError("Reference assumes one contact radius per structure")
    if tissue.name == "ligament":
        cells = bricks(np.arange(len(p)).reshape(2, 21, 22))
        density = 1142.0
    elif tissue.name == "dura":
        # Hollow legacy surface. An inward 0.32 mm wall is a modelling assumption.
        outer = p.reshape(22, 24, 3)
        radial = outer - outer.mean(axis=1, keepdims=True)
        inner = outer - 0.32 * radial / np.linalg.norm(radial, axis=-1, keepdims=True)
        p = np.concatenate((p, inner.reshape(-1, 3)))
        fixed = np.tile(fixed, 2)
        ring = np.arange(len(p)).reshape(2, 22, 24)
        cells = bricks(np.concatenate((ring, ring[:, :, :1]), axis=2))
        density = 1174.0
    elif tissue.name == "nerve":
        cells = _spokes(25, 10)
        density = 1075.0
    elif tissue.name == "muscle":
        cells = _spokes(20, 14)
        # Use the same reference density as the block for this artificial flank.
        density = 1142.0
    else:
        raise ValueError("Unknown reference")
    return Fixture(p, orient(p, cells), fixed, density, radius)


def _digest(arrays):
    digest = hashlib.sha256()
    for k, x in sorted(arrays.items()):
        x = np.asarray(x)
        digest.update(f"{k}:{x.dtype.str}:{x.shape}:".encode())
        digest.update(x.tobytes(order="C"))
    return digest.hexdigest()


def export(tissue, path):
    f = volume(tissue)
    fields = dict(
        points_mm=f.points_mm,
        cells=f.cells,
        fixed=f.fixed,
        density_kg_m3=f.density_kg_m3,
        node_radius_mm=f.node_radius_mm,
    )
    checksum = _digest(fields)
    np.savez_compressed(path, **fields, digest=checksum)
    return checksum


def load(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files if k != "digest"}
        fingerprint = _digest(arrays)
        if fingerprint != str(data["digest"]):
            raise ValueError("Mesh checksum mismatch")
    for k in ("node_radius_mm", "density_kg_m3"):
        arrays[k] = float(arrays[k])
    return Fixture(**arrays), fingerprint


def main():
    from drillbench.studio.tissue_fixture import specimen, NAMES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    path.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        print(name, export(specimen(name), path / f"{name}.npz"))


if __name__ == "__main__":
    main()
