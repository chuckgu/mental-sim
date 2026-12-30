"""Condense the undeformed material onto normal motion near one registered disk."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from drillbench.studio.current import OUTER
from drillbench.studio.mouth_patch import upper_faces
from drillbench.studio.spring_mode import fixture_id
from drillbench.studio.tissue_fixture import NAMES, specimen
from .indentation import Elastic
from .static_traction import Solid
from .tissue_mesh import volume


def candidates(tissue):
    """Retain all vertices of any upper triangle whose box reaches the disk."""
    faces = upper_faces(tissue)
    xy = tissue.rest[faces, :2]
    distance = np.maximum(0.0, np.maximum(xy.min(axis=1), -xy.max(axis=1)))
    return np.unique(faces[np.linalg.norm(distance, axis=1) <= OUTER + 1e-12])


def condense(tissue):
    material = Elastic()
    mesh = volume(tissue)
    solid = Solid(mesh, material)
    nodes = candidates(tissue)
    if np.any(mesh.fixed[nodes]) or not len(nodes):
        raise ValueError("The reference mouth must stay clear of clamps")
    retain = nodes * 3 + 2
    eye = np.eye(len(nodes))
    tangent = solid.tangent(solid.points)
    k = tangent[solid.free, :][:, solid.free].tocsc()
    f = np.zeros((len(solid.free), len(nodes)))
    f[np.searchsorted(solid.free, retain)] = eye
    response = splu(k, permc_spec="MMD_AT_PLUS_A").solve(f)
    compliance = f.T @ response
    stiffness = np.linalg.solve(compliance, eye)
    basis = np.zeros((tangent.shape[0], len(nodes)))
    basis[solid.free] = response @ stiffness
    mass = np.bincount(
        mesh.cells.ravel(),
        weights=np.repeat(mesh.density_kg_m3 * solid.volume * 1e-9 / 4, 4),
        minlength=len(mesh.points_mm),
    )
    condensed_mass = basis.T @ (np.repeat(mass, 3)[:, None] * basis)
    if not (
        np.allclose(basis[retain], eye, atol=1e-11)
        and np.max(np.abs((tangent @ basis)[solid.free] - f @ stiffness)) < 1e-10
    ):
        raise ValueError("The fixture does not balance the retained point loads")
    return dict(
        fixture=fixture_id(tissue),
        material=asdict(material),
        density_kg_m3=mesh.density_kg_m3,
        outer_mm=OUTER,
        nodes=nodes.tolist(),
        stiff_n_mm=((stiffness + stiffness.T) / 2).tolist(),
        mass_kg=((condensed_mass + condensed_mass.T) / 2).tolist(),
    ), basis


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data = {name: condense(specimen(name))[0] for name in NAMES}
    args.out.write_text(
        json.dumps(
            dict(schema="drillbench.rim-basis/1", models=data),
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    for name, model in data.items():
        print(name, len(model["nodes"]))


if __name__ == "__main__":
    main()
