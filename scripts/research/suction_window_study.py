"""Fixed-target comparison of a clamped and free spring specimen on a milled grid."""

from argparse import ArgumentParser
from dataclasses import dataclass, asdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from drillbench.engine import wp
from drillbench.studio import suction_window as model
from drillbench.studio.tissue_fixture import NAMES
from drillbench.studio.window import prepare
from drillbench.studio.probe_path import refine

POLICIES = ("free", "fixed", "closed")
END = 44_000
ON = 8_000
OFF = 32_000
SEED_ML = 2e-5
SCHEMA = "drillbench.window-aspiration/1"


@dataclass(frozen=True)
class Case:
    tissue: str
    policy: str
    n: int
    dt_us: int

    @property
    def label(self):
        return f"{self.tissue}-{self.policy}-{self.n}-{self.dt_us}"


def design():
    for n, dt, name, p in product((3, 6), (250, 125), NAMES, POLICIES):
        yield Case(name, p, n, dt)


def command(case, t_us):
    valve = -40.0 if ON <= t_us < OFF and case.policy != "closed" else None
    return model.Command(0.05 if t_us < OFF else 0.45, valve)


def paired(rows):
    if [row["label"] for row in rows] != [c.label for c in design()]:
        raise ValueError("Open or reordered triples")
    seen = {}
    for r, c in zip(rows, design(), strict=True):
        for key, condition in (
            ("source", None),
            ("geometry", c.n),
            ("device", None),
            ("seed_cells", (c.n, c.tissue)),
            ("pose_hash", c.dt_us),
        ):
            if r[key] != seen.setdefault((key, condition), r[key]):
                raise ValueError("Cannot pair different " + key)


def digest(value):
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return sha256(data).hexdigest()


def source():
    h = sha256()
    root = Path(model.__file__).resolve().parents[1]
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".cpp", ".hpp"):
            h.update(p.relative_to(root).as_posix().encode() + b"\0")
            h.update(p.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def geometry(access):
    return sha256(np.packbits(access.stock.ravel()).tobytes()).hexdigest()


def field_digest(w):
    """Fingerprint prognostic arrays, omitting temporary buffers and timing."""
    h = sha256()
    for a in (
        w.water.kind,
        w.water.face,
        w.water.phi,
        w.blood.concentration,
        w.blood.volume,
    ):
        h.update(a.numpy().tobytes())
    for a in (w.chamber.motion.y, w.chamber.motion.v):
        h.update(a.tobytes())
    return h.hexdigest()


def run(c, access, src):
    if access.box.pitch != 1 / c.n:
        raise ValueError("Mismatched fluid grid")
    start = perf_counter()
    w = model.SuctionWindow(
        access, c.tissue, quadrature=2, restrained=c.policy == "fixed"
    )
    seed_cells = w.seed(SEED_ML)
    commands = []
    uptake = 0.0
    trace = []
    for t in range(0, END, c.dt_us):
        r = w.step(command(c, t), c.dt_us * 1e-6)
        if r.flow.air or abs(r.time_s - (t + c.dt_us) * 1e-6) > 1e-12:
            raise RuntimeError("Short step")
        commands.append(r.offset_mm)
        uptake += r.flow.suction * r.flow.dt_s / 60.0
        trace.append(
            [
                r.time_s,
                r.offset_mm,
                r.displacement_mm,
                r.gap_mm,
                r.normal_mn,
                r.balance_n,
                r.flow.seal_mn,
                r.flow.pressure_mmhg,
                r.flow.suction,
                r.flow.open_fraction,
                w.water.side,
                w.water.direct_faces,
                r.contact,
            ]
        )
    result = w.report()
    wall = perf_counter() - start
    wall_end = round(OFF / c.dt_us) - 1
    idx = range(ON // c.dt_us, OFF // c.dt_us)
    active = [trace[i] for i in idx]
    return dict(
        label=c.label,
        case=asdict(c),
        source=src,
        device=wp.get_device().name,
        warp=wp.__version__,
        geometry=geometry(access),
        seed_cells=seed_cells,
        pose_hash=digest(commands),
        summary=result,
        wall_s=wall,
        diagnostics=dict(
            contact_before_close=trace[wall_end][-1],
            contact_end=trace[-1][-1],
            first_contact_ms=next((a[0] * 1000.0 for a in trace if a[-1]), None),
            peak_mn=max(a[4] for a in trace),
            impulse_mn_s=sum(a[4] for a in trace) * c.dt_us / 1e6,
            release_contact_s=sum(a[-1] for a in trace[wall_end + 1 :]) * c.dt_us / 1e6,
            seal_peak_mn=max(a[6] for a in trace),
            gap_min_mm=min(a[3] for a in trace),
            opening_min=min(a[9] for a in active),
            opening_before_close=trace[wall_end][9],
            uptake_ml=uptake,
            force_error_n=max(abs(a[5]) for a in trace),
            complement_n_mm=w.chamber.motion.max_complement,
            nodal_mm=w.chamber.motion.peak_mm,
            blood_fraction=result["blood"]["aspirated_ml"] / SEED_ML,
        ),
        trace_digest=digest(trace),
        field_digest=field_digest(w),
    )


def audit(c, row):
    s = row["summary"]
    d = row["diagnostics"]
    b = s["blood"]
    if row["case"] != asdict(c) or row["label"] != c.label or not row["seed_cells"] > 0:
        raise ValueError("Different approach or starting cloud")
    if not (
        abs(s["time_s"] - END / 1e6) < 1e-12
        and s["pressure_steps"] == END // c.dt_us
        and 0 <= s["reset_steps"] <= s["pressure_steps"]
    ):
        raise ValueError("Incomplete motion")
    if not (
        s["wall_leak"] == 0.0
        and 0 <= s["max_height_error_mm"] <= 0.5 / c.n + 1.0e-10
        and 0 <= s["max_route_mm"] <= 2 / c.n + 1.0e-10
        and all(
            0 <= s[key] <= 1e-6
            for key in ("volume_error", "water_error", "blood_error")
        )
        and 0.0 <= d["force_error_n"] < 1e-8
        and 0 <= d["complement_n_mm"] <= 1e-10
        and d["gap_min_mm"] >= -1e-10
        and 0 <= d["opening_min"] <= d["opening_before_close"] <= 1.0
    ):
        raise ValueError("Unresolved boundary or failed conservation check")
    if not (
        0 <= s["no_bottom_ml"] <= s["side_ml"] + 1.0e-13
        and 0 <= s["side_ml"] <= s["aspirated_ml"] + 1.0e-13
        and math.isclose(s["aspirated_ml"], d["uptake_ml"], abs_tol=1e-9, rel_tol=1e-6)
    ):
        raise ValueError("Face and circuit suction differ")
    recovered = sum(
        b[k + "_ml"] for k in ("liquid", "storage", "portal", "aspirated", "reverse")
    )
    if not (
        0 <= b["min_c"] <= b["max_c"] <= 1
        and b["wall_ml"] == b["vein_ml"] == 0.0
        and abs(b["initial_ml"] - SEED_ML) < 1e-14
        and abs(recovered - SEED_ML) <= 1e-6 * SEED_ML
        and 0 <= d["blood_fraction"] <= 1 + 1e-6
        and abs(d["blood_fraction"] * SEED_ML - b["aspirated_ml"]) < 1.0e-14
    ):
        raise ValueError("Tracer recovery failed")
    if not (
        0 <= s["contact_s"] <= s["time_s"]
        and (s["events"] > 0)
        == (d["first_contact_ms"] is not None)
        == (s["contact_s"] > 0.0)
    ):
        raise ValueError("Unpaired reaction and contact")
    if c.policy != "free" and (
        s["contact_s"] or s["events"] or d["nodal_mm"] or d["peak_mn"]
    ):
        raise ValueError("Unexpected movement in the control")
    if not (
        0 <= d["release_contact_s"] <= s["contact_s"] + 1e-12
        and 0 <= d["impulse_mn_s"] <= d["peak_mn"] * s["contact_s"] + 1e-9
    ):
        raise ValueError("Impossible contact duration or impulse")
    if c.policy == "closed" and (
        s["aspirated_ml"] or b["aspirated_ml"] or d["seal_peak_mn"]
    ):
        raise ValueError("Extraction through a closed valve")
    if c.policy == "fixed" and s["peak_support_mn"] != d["seal_peak_mn"]:
        raise ValueError("Missing clamp reaction")
    if c.policy != "fixed" and s["peak_support_mn"]:
        raise ValueError("External support on a free specimen")
    digest(row)


def save(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--only", nargs="+", choices=[c.label for c in design()])
    args = p.parse_args()
    if args.only and args.out:
        p.error("Collect all arms together")
    args.work.mkdir(exist_ok=True, parents=True)
    cases = list(design())
    selected = [c for c in cases if not args.only or c.label in args.only]
    if not args.out:
        prep = prepare()
        stock = {3: prep, 6: refine(prep)}
        src = source()
    rows = []
    for i, c in enumerate(selected, 1):
        path = args.work / (c.label + ".json")
        if args.out or path.exists():
            row = json.loads(path.read_text())
            audit(c, row)
            if not args.out and (
                row["source"] != src
                or row["device"] != wp.get_device().name
                or row["warp"] != wp.__version__
                or row["geometry"] != geometry(stock[c.n])
            ):
                raise ValueError(
                    "Use a separate directory for this solver, device or preparation"
                )
        else:
            print(i, "start", c.label, flush=True)
            row = run(c, stock[c.n], src)
            audit(c, row)
            save(path, row)
            print(
                i,
                "done",
                c.label,
                row["summary"]["events"],
                row["diagnostics"]["blood_fraction"],
                row["wall_s"],
                flush=True,
            )
        rows.append(row)
    if args.out:
        paired(rows)
        if len({r["warp"] for r in rows}) != 1:
            raise ValueError("Mixed solver environments")
        save(
            args.out,
            dict(
                schema=SCHEMA,
                task=model.TASK,
                engine=model.ENGINE,
                seed_ml=SEED_ML,
                open_us=ON,
                close_us=OFF,
                duration_us=END,
                records=rows,
            ),
        )


if __name__ == "__main__":
    main()
