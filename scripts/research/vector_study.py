"""Execute all declared off-centre and central tissue paths in VECTOR.md."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from drillbench.studio.tissue_fixture import specimen
from drillbench.studio.vector_surface import Surface, Grip

from .indentation import Elastic
from .static_traction import Solid
from .tissue_mesh import volume
from . import vector_plan as plan, vector_reference


class Fixture:
    """One linear operator and rest mesh per tissue, shared by all grips."""

    def __init__(self, name):
        self.name = name
        tissue = specimen(name)
        mesh = volume(tissue)
        self.solid = Solid(mesh, Elastic())
        self.surface = Surface(tissue, self.solid, mesh.density_kg_m3)
        self.disks = {}

    def grip(self, site):
        if site not in self.disks:
            self.disks[site] = Grip(self.surface, site, plan.RADIUS_MM)
        return self.disks[site]


def passes(r):
    return bool(
        "failure" not in r
        and r["force_fraction"] <= plan.FORCE_FRACTION
        and r["top_mm"] <= plan.MOTION_MM
        and r["return_mm"] <= plan.MOTION_MM
        and r["min_linear_j"] > 0.0
    )


def extent(rows):
    if len(rows) != len(plan.DEPTHS):
        raise ValueError("Missing stations")
    through = 0.0
    for mm, row in zip(plan.DEPTHS, rows, strict=True):
        if not passes(row):
            break
        through = mm
    return through


def _reference(fixture, disk, path):
    try:
        c = vector_reference.Constraint(fixture.solid, disk.weights)
        yield from c.trace(path.unit, plan.DEPTHS)
    except ArithmeticError as exc:
        while True:
            yield str(exc)


def measure(fixture, path):
    if path.tissue != fixture.name:
        raise ValueError("Tissue mismatch")
    solid = fixture.solid
    top = fixture.surface.nodes
    disk = fixture.grip(path.site_mm)
    unit = np.asarray(path.unit)
    ref = _reference(fixture, disk, path)
    rows = []
    for depth in plan.DEPTHS:
        target = depth * unit
        f, u = disk.impose(target)
        # Evaluate det(F) without rejecting inverted linear predictions.
        deformed = (solid.points + u)[solid.cells]
        j = np.linalg.det(deformed.transpose(0, 2, 1) @ solid.grad)
        r = dict(
            mm=depth,
            linear_n=f.tolist(),
            min_linear_j=float(j.min()),
            energy_linear_n_mm=float(0.5 * f @ target),
        )
        q = next(ref)
        if isinstance(q, str):
            r["failure"] = q
        else:
            if not (q.min_j > 0 and q.residual_n <= 1e-8 and q.constraint_mm <= 1e-9):
                raise ValueError("Unbalanced reference")
            applied = q.force_n
            a = np.linalg.norm(applied)
            if not a > 0:
                raise ValueError("Zero reference force")
            angle = np.arctan2(np.linalg.norm(np.cross(applied, f)), applied @ f)
            err = u[top] - (q.points[top] - solid.points[top])
            back = disk.compliance_mm_n @ applied
            r.update(
                ref_n=applied.tolist(),
                force_fraction=float(np.linalg.norm(f - applied) / a),
                angle_deg=float(np.degrees(angle)),
                top_mm=float(np.linalg.norm(err, axis=1).max()),
                mean_return_mm=back.tolist(),
                return_mm=float(np.linalg.norm(back - target)),
                energy_reference_n_mm=q.energy_n_mm,
                residual_n=q.residual_n,
                constraint_mm=q.constraint_mm,
                min_j=q.min_j,
            )
        r["pass"] = passes(r)
        rows.append(r)
    return dict(
        path=asdict(path),
        centre_mm=list(path.site_mm),
        unit=list(path.unit),
        area_mm2=disk.area_mm2,
        through_mm=extent(rows),
        rows=rows,
    )


def audit(rows):
    if [r["path"] for r in rows] != [asdict(p) for p in plan.paths()]:
        raise ValueError("Missing, duplicate or unexpected path")
    for block, path in zip(rows, plan.paths(), strict=True):
        data = block["rows"]
        if (
            tuple(block["centre_mm"]) != path.site_mm
            or tuple(block["unit"]) != path.unit
            or not 0 < block["area_mm2"] <= np.pi * plan.RADIUS_MM**2 + 1e-12
            or tuple(r["mm"] for r in data) != plan.DEPTHS
            or block["through_mm"] != extent(data)
        ):
            raise ValueError("Inconsistent path")
        failed = False
        for r in data:
            if r["pass"] != passes(r):
                raise ValueError("Inconsistent station")
            if "failure" in r:
                failed = True
                continue
            if failed or not (
                r["residual_n"] <= 1e-8
                and r["constraint_mm"] <= 1e-9
                and r["min_j"] > 0.0
            ):
                raise ValueError("Invalid reference state")
            f = np.asarray(r["ref_n"])
            u = np.asarray(r["mean_return_mm"])
            target = np.asarray(path.unit) * r["mm"]
            predicted = np.asarray(r["linear_n"])
            if (
                abs(
                    np.linalg.norm(f - predicted) / np.linalg.norm(f)
                    - r["force_fraction"]
                )
                > 1e-12
                or abs(np.linalg.norm(u - target) - r["return_mm"]) > 1e-12
                or abs(float(0.5 * predicted @ target) - r["energy_linear_n_mm"])
                > 1e-12
            ):
                raise ValueError("Inconsistent force, displacement or work")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    results = []
    fixture = None
    for i, path in enumerate(plan.paths(), 1):
        if fixture is None or fixture.name != path.tissue:
            fixture = Fixture(path.tissue)
        r = measure(fixture, path)
        results.append(r)
        print(
            i,
            path.tissue,
            path.location,
            path.direction,
            r["through_mm"],
            next((row["failure"] for row in r["rows"] if "failure" in row), ""),
            flush=True,
        )
    audit(results)
    result = dict(
        material=asdict(Elastic()),
        radius_mm=plan.RADIUS_MM,
        limits=dict(force_fraction=plan.FORCE_FRACTION, motion_mm=plan.MOTION_MM),
        cases=results,
    )
    a.out.write_text(
        json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    )


if __name__ == "__main__":
    main()
