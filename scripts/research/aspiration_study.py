"""Central mouth contact, exposure time and recovery after valve closure."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

from drillbench.studio.aspiration import Command, Chamber, Supply, ENGINE, TASK
from drillbench.studio.tissue_fixture import NAMES
from drillbench.studio import surface_aspiration as local


@dataclass(frozen=True)
class Case:
    name: str
    clearance_mm: float
    vacuum_mmhg: float | None
    dt_us: float = 250
    quadrature: int = 1

    @property
    def base(self):
        return self.name, self.clearance_mm, self.vacuum_mmhg


def design():
    for name, g, v in product(
        NAMES, (0.05, 0.15, 0.25, 0.35), (None, 0.0, -20.0, -40.0, -80.0, -120.0)
    ):
        for dt, m in [(250, 1), (125, 1), (250, 2)]:
            yield Case(name, g, v, dt, m)


def run(case, *, duration=0.2, release=0.1, surface=False):
    """Hold the tool above the undeformed contact plane, then close the valve."""
    m = case.quadrature
    if surface:
        env = local.SurfaceChamber(
            case.name, initial_mm=case.clearance_mm, quadrature=m
        )
    else:
        env = Chamber(
            case.name,
            initial_mm=case.clearance_mm,
            sectors=64 * m,
            rings=12 * m,
            lip=4 * m + 1,
        )
    dt = case.dt_us * 1.0e-6
    hold = round(duration / dt)
    wait = round(release / dt)
    if (
        min(hold, wait) < 1
        or abs(hold * dt - duration) + abs(wait * dt - release) > 1.0e-10
    ):
        raise ValueError("Expected two nonempty windows with whole steps")
    on = Command(case.clearance_mm, case.vacuum_mmhg)
    off = Command(case.clearance_mm, None)
    s0 = env.opening()
    fixed_p = initial = env.pressure
    suction = fixed = outlet = inlet = 0.0
    onset = detach = None
    reach = peak = drive = impulse = balance = overlap = 0.0
    pressure_min = env.pressure
    t = perf_counter()
    for j in range(hold + wait):
        obs = env.step(on if j < hold else off, dt)
        if env.air:
            raise RuntimeError("Air ingress outside the local comparison")
        reading = obs.flow
        inlet += reading.inlet * dt / 60.0
        outlet += reading.outlet * dt / 60.0
        suction += reading.suction * dt / 60.0
        impulse += obs.normal_mn * dt
        pressure_min = min(pressure_min, env.pressure)
        reach = max(reach, abs(obs.displacement_mm))
        overlap = max(overlap, -obs.gap_mm)
        peak = max(peak, obs.normal_mn)
        drive = max(drive, reading.seal_mn)
        balance = max(balance, abs(obs.balance_n))
        if j < hold:
            control = env.circuit.step(
                fixed_p, dt, Supply(env.height_cm, on.vacuum_mmhg), open_fraction=s0
            )
            fixed_p = control.pressure_mmhg
            fixed += control.suction * dt / 60.0
            if onset is None and obs.contact:
                onset = 1000 * obs.time_s
            if j + 1 == hold:
                before = obs
                s_end = env.opening()
        elif before.contact and detach is None and not obs.contact:
            detach = 1000 * (obs.time_s - duration)
    water = abs(
        inlet - suction - outlet - env.circuit.compliance * (env.pressure - initial)
    )
    if water > 1.0e-8 or balance > 1.0e-8 or overlap > 1.0e-10:
        raise RuntimeError("Local balance or nonpenetration failed")
    data = dict(
        case=asdict(case),
        contact=env.events > 0,
        events=env.events,
        attached_before_close=before.contact,
        attached_after_release=env.contact,
        onset_ms=onset,
        detach_ms=detach,
        contact_ms=1000 * env.contact_s,
        peak_excursion_mm=reach,
        extrapolated=reach > 0.5,
        peak_reaction_mn=peak,
        hold_reaction_mn=before.normal_mn,
        impulse_mn_s=impulse,
        peak_traction_mn=drive,
        end_excursion_mm=obs.displacement_mm,
        opening_start=s0,
        opening_end=s_end,
        min_pressure_mmhg=pressure_min,
        hold_suction_ml=suction,
        fixed_suction_ml=fixed,
        water_error_ml=water,
        force_error_n=balance,
        overlap_mm=overlap,
        wall_s=perf_counter() - t,
    )

    if surface:
        data.update(
            nodal_peak_mm=env.motion.peak_mm,
            max_complement_n_mm=env.motion.max_complement,
        )
    return data


def check(row, case, *, surface=False):
    """Audit the 200 ms hold and 100 ms release without dropping transient hits."""
    if surface != ("nodal_peak_mm" in row) or surface != ("max_complement_n_mm" in row):
        raise ValueError("Cannot mix surface models")
    if surface and not (
        0.0 <= row["max_complement_n_mm"] <= 1e-10 and row["nodal_peak_mm"] >= 0.0
    ):
        raise ValueError("Invalid surface contact")
    if row["case"] != asdict(case):
        raise ValueError("Unpaired comparison")
    if not all(
        math.isfinite(x) for key, x in row.items() if key != "case" and x is not None
    ):
        raise ValueError("Invalid measurement")
    if any(
        not 0.0 <= row[k] <= upper
        for k, upper in (
            ("force_error_n", 1e-8),
            ("water_error_ml", 1e-8),
            ("overlap_mm", 1e-10),
            ("contact_ms", 300.0 + 1e-8),
            ("opening_start", 1.0),
            ("opening_end", 1.0),
            ("hold_reaction_mn", row["peak_reaction_mn"]),
        )
    ):
        raise ValueError("Impossible balance, aperture or contact measurement")
    if case.vacuum_mmhg is None and (
        row["events"] or row["hold_suction_ml"] or row["fixed_suction_ml"]
    ):
        raise ValueError("Actuation under a closed valve")
    event = row["contact"]
    before = row["attached_before_close"]
    if (
        event != (row["events"] > 0)
        or event != (row["contact_ms"] > 0)
        or event != (row["peak_reaction_mn"] > 1e-8)
        or before != (row["hold_reaction_mn"] > 1e-8)
        or (
            row["onset_ms"] is not None
            and not (event and 0 < row["onset_ms"] <= 200.0 + 1e-8)
        )
        or (before and row["onset_ms"] is None)
        or (
            row["detach_ms"] is not None
            and not (before and 0 < row["detach_ms"] <= 100.0 + 1e-8)
        )
        or (before and not row["attached_after_release"] and row["detach_ms"] is None)
    ):
        raise ValueError("Contact transitions disagree with reactions")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--name", choices=NAMES)
    cli.add_argument(
        "--surface", action="store_true", help="Independent surface heights, /2"
    )
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.name and args.out:
        cli.error("Collect all structures together")
    rows = []
    for n, c in enumerate(design()):
        if args.name and c.name != args.name:
            continue
        prefix = "surface-" if args.surface else ""
        dest = args.directory / f"{prefix}{n:03d}.json"
        if not args.out:
            data = run(c, surface=args.surface)
            dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            print(n, c, data["events"], round(data["wall_s"], 3), flush=True)
        else:
            data = json.loads(dest.read_text())
            check(data, c, surface=args.surface)
            rows.append(data)
    if args.out:
        task, engine = (local.TASK, local.ENGINE) if args.surface else (TASK, ENGINE)
        data = dict(task=task, engine=engine, hold_s=0.2, release_s=0.1, cases=rows)
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
