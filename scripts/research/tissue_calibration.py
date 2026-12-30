"""Fit a one-coordinate response to three Newton training loads per fixture."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from drillbench.studio.spring_mode import Mode, Sphere, static, Legacy, fixture_id
from drillbench.studio.tissue_fixture import specimen, NAMES

from .patch_reference import protocols, read
from .tissue_mesh import load, volume
from .newton_vbd import Protocol


@dataclass
class Reference:
    protocol: Protocol
    force_n: float
    final_mm: np.ndarray
    report: dict
    history: np.ndarray


def partition(samples):
    expected = protocols("fit")
    if samples.keys() != expected.keys() or any(
        samples[k].protocol != p for k, p in expected.items()
    ):
        raise ValueError("Use only the three predefined training motions")


def fetch(directory, mesh_dir, tissue, group):
    mesh, digest = load(mesh_dir / f"{tissue.name}.npz")
    expected = volume(tissue)
    if (
        not np.array_equal(mesh.points_mm, expected.points_mm)
        or not np.array_equal(mesh.cells, expected.cells)
        or not np.array_equal(mesh.fixed, expected.fixed)
        or mesh.node_radius_mm != expected.node_radius_mm
        or mesh.density_kg_m3 != expected.density_kg_m3
    ):
        raise ValueError("Reference mesh disagrees with the local fixture")
    samples = {}
    for arm, p in protocols(group).items():
        row, history, points = read(directory, tissue.name, arm, p, digest)
        samples[arm] = Reference(p, row["mean"]["load_n"], points, row, history)
    return samples, mesh, digest


def fit_mode(tissue, samples):
    partition(samples)
    n = len(tissue.rest)
    displacements = []
    for sample in samples.values():
        difference = sample.final_mm[:n] - tissue.rest
        difference[tissue.fixed] = 0.0
        displacements.append(difference.ravel() / sample.protocol.depth_mm)
    _, values, directions = np.linalg.svd(
        np.asarray(displacements), full_matrices=False
    )
    phi = directions[0].reshape(-1, 3)
    z = tissue.touch_z(2.0)
    idx = int(np.argmin(np.linalg.norm(tissue.rest - [0.0, 0.0, z], axis=1)))
    if values[0] == 0 or abs(phi[idx, 2]) < 1.0e-9:
        raise ValueError("No identifiable central movement")
    phi = phi / -phi[idx, 2]
    phi[tissue.fixed] = 0.0
    retained = float(values[0] ** 2 / (values**2).sum())
    return Mode(tissue, phi), retained


def fit_load(mode, samples):
    partition(samples)
    sphere = Sphere(mode, 2.0, 1000.0)

    def loss(log_scale):
        s = math.exp(log_scale)
        total = 0.0
        for ref in samples.values():
            if not ref.force_n > 0:
                raise ValueError("A positive reference is required")
            _, pred = static(mode, s, sphere, ref.protocol.depth_mm)
            total += (pred / ref.force_n - 1) ** 2
        return total

    out = minimize_scalar(
        loss, method="bounded", bounds=(-16.0, 5.0), options={"xatol": 1.0e-11}
    )
    if not out.success or not -15.999 < out.x < 4.999:
        raise RuntimeError("No interior fit for the unit conversion")
    return float(math.exp(out.x))


def modal_mass(mesh, phi):
    # Distribute each tetrahedron's physical mass equally to its four vertices.
    x = mesh.points_mm[mesh.cells]
    volume_mm3 = np.linalg.det(x[:, 1:] - x[:, :1]) / 6
    if np.any(volume_mm3 <= 0):
        raise ValueError("Expected positive volumes")
    if len(phi) != len(mesh.points_mm):
        # Inward copy of the unpaired shell in the Newton fixture moves with its wall.
        if len(mesh.points_mm) != 2 * len(phi):
            raise ValueError("Reference points do not match the response")
        phi = np.concatenate((phi, phi))
    m = mesh.density_kg_m3 * 1e-9 * volume_mm3
    return float(m @ np.sum(phi[mesh.cells] ** 2, axis=2).mean(axis=1))


def legacy_run(tissue, p):
    baseline = Legacy(tissue)
    z = tissue.touch_z(p.radius_mm)
    centre = int(np.argmin(np.linalg.norm(tissue.rest - [0.0, 0.0, z], axis=1)))
    history = []
    for d in p.path:
        result = baseline.step([0.0, 0.0, z - d], p.dt_ms * 0.001, p.radius_mm)
        history.append((result, tissue.rest[centre, 2] - baseline.q[centre, 2]))
    return np.array(history), baseline.q


def calibration(tissue, refs, mesh, digest):
    partition(refs)
    if not all(r.report["diagnostic"]["balanced"] for r in refs.values()):
        raise ValueError("Training set includes an unsettled reference")
    mode, fraction = fit_mode(tissue, refs)
    scale = fit_load(mode, refs)
    # Independent units-only comparison. No spatial correction to this control.
    ratios = []
    for ref in refs.values():
        trace, _ = legacy_run(tissue, ref.protocol)
        ratios.append(float(trace[ref.protocol.first :, 0].mean()) / ref.force_n)
    ratios = np.asarray(ratios)
    direct = float(ratios.sum() / (ratios @ ratios))
    return dict(
        name=tissue.name,
        mesh=digest,
        fixture=fixture_id(tissue),
        retained=fraction,
        n_per_unit=scale,
        legacy_n_per_unit=direct,
        mass_kg=modal_mass(mesh, mode.phi),
        damping_ratio=0.1,
        fit={
            k: dict(load_n=v.force_n, digest=v.report["digest"])
            for k, v in refs.items()
        },
        shape=mode.phi.tolist(),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    models = {}
    for name in NAMES:
        tissue = specimen(name)
        refs, mesh, digest = fetch(args.directory, args.mesh, tissue, "fit")
        row = calibration(tissue, refs, mesh, digest)
        print(
            name,
            *[
                row[k]
                for k in ("retained", "n_per_unit", "legacy_n_per_unit", "mass_kg")
            ],
            flush=True,
        )
        models[name] = row
    payload = dict(schema="drillbench.central-springs/1", models=models)
    args.out.write_text(
        json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
