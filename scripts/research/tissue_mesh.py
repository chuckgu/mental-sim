"""Transfer a CT-free mesh between incompatible Studio and Newton environments."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from drillbench.studio.tetra_mesh import Fixture, volume as volume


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
