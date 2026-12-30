"""Compare the same held load on one mode and all free tetrahedral nodes."""

from dataclasses import asdict
import numpy as np
from scipy.optimize import brentq

from drillbench.studio.aspiration import Chamber, Command
from .indentation import Elastic
from .rim_reference import Rim
from .static_traction import Solid
from .tissue_mesh import volume


class Footprint:
    """Lift the last scalar pressure reading back to the tissue nodes."""

    def __init__(self, chamber):
        self.a = chamber.lip.surface
        self.valid = np.isfinite(self.a.z)
        self.top = float(self.a.z.max())

    def loading(self, q, gap):
        a = self.a
        h = (q[a.ids, 2] * a.interp).sum(axis=1).reshape(a.z.shape)
        h[~self.valid] = -np.inf
        # Form the local height difference first. At g=r/2 an absolute
        # coordinate sum can manufacture a tiny covered area from roundoff.
        clearance = (self.top - h.max(axis=1)) + gap
        blocked = np.clip(1.0 - 2.0 * clearance / a.bore, 0.0, 1.0)
        # Normalize only over the part covered by tissue, keeping holes open.
        fractions = blocked @ a.weights
        total = float(fractions.sum())
        opened = float(np.clip(1.0 - total / a.sectors, 0.0, 1.0))
        if opened == 1.0:
            return opened, np.zeros_like(fractions)
        if opened < 1e-12:
            opened = 0.0
        return opened, (fractions / total if total else np.zeros_like(fractions))


def hold(chamber, case, foot):
    dt = case.dt_us * 1e-6
    action = Command(case.clearance_mm, case.vacuum_mmhg)
    for _ in range(round(0.2 / dt) - 1):
        chamber.step(action, dt)
    spring = chamber.spring
    x = spring.x
    s, weights = foot.loading(spring.mode.points(x), case.clearance_mm)
    obs = chamber.step(action, dt)
    _, leverage = chamber.lip.state(case.clearance_mm, x)
    if (
        abs(s - obs.flow.open_fraction) > 1e-11
        or abs(obs.flow.seal_mn * (weights @ spring.mode.phi[:, 2] + leverage)) > 1e-10
    ):
        raise RuntimeError("Applied traction is not the measured load")
    return obs, weights


def modal(chamber, offset, upward_n):
    spring = chamber.spring
    limit, arm = chamber.lip.limit(offset)
    generalized = float(spring.mode.phi[:, 2] @ upward_n)

    def residual(x):
        return spring.scale * spring.mode.generalized(x) - generalized

    if residual(limit) >= 0.0:
        x = limit
        normal = residual(x) / arm
    else:
        x = brentq(residual, limit, 0.0, xtol=1e-13)
        normal = 0.0
    return spring.mode.points(x), dict(
        gap_mm=max(0.0, chamber.lip.gap(offset, x)),
        rim_mn=normal * 1000.0,
        residual_n=abs(residual(x) - arm * normal),
    )


def compare(case):
    if case.quadrature != 1 or case.dt_us != 250:
        raise ValueError("Reference uses only the 96 nominal commands")
    c = Chamber(case.name, initial_mm=case.clearance_mm)
    offset = case.clearance_mm
    a = Footprint(c)
    obs, w = hold(c, case, a)
    upward_n = obs.flow.seal_mn * 1e-3 * w
    vacuum = case.vacuum_mmhg

    level = a.top + offset

    def record(points, result, *, surface=a):
        s, _ = surface.loading(points, level - surface.top)
        flow = 0.0 if vacuum is None else c.circuit.tube.flow(c.pressure - vacuum, s)
        result.update(
            plane_mm=level,
            opening=s,
            rate_ml_min=flow,
            contact=result["rim_mn"] > 1e-8,
            highest_rise_mm=float(
                (points[: len(w), 2] - c.spring.mode.tissue.rest[:, 2]).max()
            ),
            load_rise_mm=float(
                w @ (points[: len(w), 2] - c.spring.mode.tissue.rest[:, 2])
            ),
        )
        return result

    projected = record(*modal(c, offset, upward_n))
    mesh = volume(c.spring.mode.tissue)
    solid = Solid(mesh, Elastic())
    rim = Rim.sample(solid, a.a)
    applied = np.zeros_like(solid.points)
    applied[: len(w), 2] = upward_n
    full = record(*rim.solve(applied, offset))
    # Refine the unilateral constraints and aperture measurement. The same
    # nodal force vector and absolute height act in both solves.
    c2 = Chamber(case.name, initial_mm=offset, sectors=128, rings=24, lip=9)
    b = Footprint(c2)
    rim2 = Rim.sample(solid, b.a)
    fine_modal = record(*modal(c2, level - b.top, upward_n), surface=b)
    fine = record(*rim2.solve(applied, level - b.top), surface=b)
    for r in (full, fine):
        if abs(r["rim_mn"] - r["support_mn"] - obs.flow.seal_mn) > 1e-5:
            raise ValueError("Clamps and rim do not carry the applied load")
    return dict(
        case=asdict(case),
        pressure_mmhg=c.pressure,
        applied_mn=obs.flow.seal_mn,
        nodal_mn=[
            [int(i), float(upward_n[i] * 1000.0)] for i in np.flatnonzero(upward_n)
        ],
        dynamic=dict(
            contact=obs.contact,
            rim_mn=obs.normal_mn,
            opening=obs.flow.open_fraction,
            rate_ml_min=obs.flow.suction,
        ),
        modal=projected,
        deformed=full,
        fine_modal=fine_modal,
        fine_deformed=fine,
    )


def main():
    from argparse import ArgumentParser
    from pathlib import Path
    import json
    from .aspiration_study import design
    from drillbench.studio.tissue_fixture import NAMES

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--name", choices=NAMES)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.name and args.out:
        cli.error("Collect all fixtures together")
    args.directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, case in enumerate(design()):
        if (
            case.dt_us != 250
            or case.quadrature != 1
            or args.name
            and args.name != case.name
        ):
            continue
        path = args.directory / f"{i:03d}.json"
        if not args.out:
            row = compare(case)
            path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            print(
                i,
                case.name,
                case.clearance_mm,
                case.vacuum_mmhg,
                *[round(row[k]["rim_mn"], 5) for k in ("dynamic", "modal", "deformed")],
                flush=True,
            )
        else:
            row = json.loads(path.read_text())
            if row["case"] != asdict(case):
                raise ValueError("Mixed loads")
            rows.append(row)
    if args.out:
        args.out.write_text(
            json.dumps(
                dict(schema="drillbench.rim/1", cases=rows), indent=2, allow_nan=False
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
