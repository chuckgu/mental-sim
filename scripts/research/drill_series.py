"""Paired drill-heat design. Compute local records, then collect complete families."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import product, groupby
import json
import math
from pathlib import Path

from drillbench.studio import drill_heat as dh
from drillbench.studio.drill_source import Tape, LEVELS, Crossing
from drillbench.studio.wet import MIXED, ACCESS_TASK
from . import drill_work as work
from .drill_film import film

TOOLS = ("fluted", "diamond")
MEDIA = ("flow", "still", "air")
SHARES = (5, 15, 30)
SPIN = (5, 50, 95)
AFTER = (50, 95)
RELEASE = (100, 50)
POST = 20.0


@dataclass(frozen=True)
class Case:
    tool: str
    medium: str
    share: int = 15
    spin: int = 50
    after: int = 50
    release: int = 100
    n: int = 3
    ms: int = 2
    control: bool = False

    def __post_init__(self):
        water = self.medium != "air"
        if not (
            self.tool in TOOLS
            and self.medium in MEDIA
            and self.share in SHARES
            and self.n in (3, 6)
            and self.ms in (1, 2)
            and type(self.control) is bool
            and (
                self.spin in SPIN and self.after in AFTER and self.release in RELEASE
                if water
                else (self.spin, self.after, self.release) == (0, 0, 0)
            )
        ):
            raise ValueError("Outside the drill comparison")

    @property
    def label(self):
        return (
            f"{work.label(*self.stream)}-{self.medium}-{self.share}-{self.spin}-{self.after}-{self.release}"
            + ("-off" if self.control else "")
        )

    @property
    def stream(self):
        return self.tool, self.n, self.ms


def base(tool, medium):
    return (
        Case(tool, medium)
        if medium != "air"
        else Case(tool, medium, spin=0, after=0, release=0)
    )


def primary():
    ordered = []
    for tool, m in product(TOOLS, MEDIA):
        if m == "air":
            ordered.extend(replace(base(tool, m), share=p) for p in SHARES)
        else:
            ordered.extend(
                Case(tool, m, p, s, a, u)
                for p, s, a, u in product(SHARES, SPIN, AFTER, RELEASE)
            )
        ordered.append(replace(base(tool, m), control=True))
    return tuple(ordered)


def selection(rows):
    """First maximum over the three branches, within each tool and medium."""
    cases = primary()
    if set(rows) != set(cases):
        raise ValueError("Incomplete thermal comparison")
    chosen = []
    for t, m in product(TOOLS, MEDIA):
        hottest = max(
            (c for c in cases if c.tool == t and c.medium == m and not c.control),
            key=lambda c: max(depth["canal_c"] for depth in rows[c]),
        )
        chosen.extend((base(t, m), hottest))
    return tuple(dict.fromkeys(chosen))


def refine(chosen):
    return tuple(
        replace(c, n=n, ms=ms) for n, ms in ((3, 1), (6, 2), (6, 1)) for c in chosen
    )


def digest(data):
    return sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def fingerprint(data):
    """Clock and cell count must match, and scalar h is recomputed from u."""
    if not (
        data["engine"] == MIXED
        and data["task"] == ACCESS_TASK
        and data["mechanics"] == 1
        and data["length_mm"] == 3
        and data["reach_mm"] == 1
        and not data["withdraw"]
        and data["irrigation_ml_min"] == 170
        and data["suction_ml_min"] == 0
        and data["pitch_mm"] == 1 / 3
        and 0 <= data["peak_relative"] <= 1.0e-6
    ):
        raise ValueError("Unexpected wall-speed diagnostic")
    rows = data["observations"]
    for index, r in enumerate(rows, start=1):
        if not (
            math.isclose(r["time_s"], index / 10, abs_tol=1.0e-10)
            and r["phase"] == ("spin" if r["rotation_rpm"] > 0 else "hold")
            and 0 <= r["rotation_rpm"] <= 80000
            and r["count"] >= 0
        ):
            raise ValueError("Incompatible sample clock")
    for phase in ("spin", "hold"):
        pooled = data["pooled"][phase]
        sub = [r for r in rows if r["phase"] == phase]
        if not (
            pooled["frames"] == len(sub)
            and pooled["cells"] == sum(r["count"] for r in sub) > 0
            and pooled["empty"] == sum(r["count"] == 0 for r in sub)
        ):
            raise ValueError("Inconsistent wall support")
        for measurement in [pooled] + [r for r in sub if r["count"]]:
            prev = 0.0
            for p in SPIN:
                u = measurement[f"p{p}_mm_s"]
                if not (
                    prev <= u < math.inf
                    and math.isclose(
                        measurement[f"h{p}_w_m2k"], float(film(u)), rel_tol=1e-11
                    )
                ):
                    raise ValueError("Inconsistent free-stream speed or h")
                prev = u
    return digest(data)


def read_film(path):
    """Reject a legacy estimate that pooled unreachable pockets with free liquid."""
    data = json.loads(path.read_text())
    if data.get("connected_to") != "inlet" or "unfiltered" not in data:
        raise ValueError("Regenerate drill_film with inlet connectivity")
    fingerprint(data)
    for phase in ("spin", "hold"):
        all_cells = data["unfiltered"][phase]
        counts = [
            r.get("excluded") for r in data["observations"] if r["phase"] == phase
        ]
        if (
            any(type(x) is not int or x < 0 for x in counts)
            or len(counts) != all_cells["frames"]
            or all_cells["cells"] != data["pooled"][phase]["cells"] + sum(counts)
        ):
            raise ValueError("Unexpected excluded wall-cell count")
    return data


def prescribe(case, wall):
    if case.medium == "air":
        bath = dh.AIR
    else:
        speed = wall["pooled"]
        bath = dh.Bath(
            speed["spin"][f"h{case.spin}_w_m2k"],
            2.0,
            150.0 if case.medium == "flow" else 0.0,
            after_w_m2k=speed["hold"][f"h{case.after}_w_m2k"],
        )
    return dh.Spec(
        bath=bath,
        bone=case.share / 100.0,
        other_to_water=case.release / 100.0,
        heat_scale=0.0 if case.control else 1.0,
    )


def solve(tape, case, cfg):
    d = dh.Domain.from_layers(tape.layers, 1 / case.n, cfg)
    return dh.branch(tape, d, post_s=POST, cool_step_s=0.001 * case.ms)


def balance(q, heat, cfg):
    """Re-sum the three accounts from their components, not the reported errors."""

    def expect(value, total):
        if not math.isclose(value, total, rel_tol=1.0e-10, abs_tol=1.0e-10):
            raise ValueError("Unbalanced energy account")

    if any(not math.isfinite(v) for v in q.values()):
        raise ValueError("Nonfinite energy or temperature")
    expect(q["input_j"], heat)
    expect(q["to_bone_j"], heat * cfg.bone)
    expect(q["to_burr_j"], heat * (1.0 - cfg.bone))
    expect(q["burr_to_water_j"], q["to_burr_j"] * cfg.other_to_water)
    expect(q["tool_j"], q["to_burr_j"] - q["burr_to_water_j"])
    expect(q["to_water_j"] if not cfg.bath.volume_ml else q["to_air_j"], 0.0)
    expect(q["wall_j"], q["to_water_j"] + q["to_air_j"] - q["burr_to_water_j"])
    expect(
        q["water_j"], dh.WATER_C * cfg.bath.volume_ml * (q["bulk_c"] - cfg.bath.inlet_c)
    )
    retained = math.fsum(q[k] for k in ("stored_j", "chips_j", "vapor_j"))
    outlet = q["effluent_j"] + q["water_j"]
    residuals = {
        "bone_error_j": q["to_bone_j"] - retained - q["wall_j"],
        "water_error_j": q["to_water_j"] - outlet,
        "error_j": heat - retained - q["tool_j"] - q["to_air_j"] - outlet,
    }
    for k, e in residuals.items():
        expect(q[k], e)
        if abs(e) > 1.0e-6 * max(heat, 1.0e-6):
            raise ValueError("Unbalanced heat")
    if q["vapor_j"] < 0 or (cfg.bath.flow_ml_min == 0 and q["effluent_j"] != 0):
        raise ValueError("Unphysical sink")


def verify(stops, case, cfg, rows):
    if tuple(s.target_mm for s in stops) != LEVELS or len(rows) != len(stops):
        raise ValueError("Missing stop")
    for s, r in zip(stops, rows, strict=True):
        cut = r["cutting"]
        if not (
            s.target_mm == r["target_mm"]
            and r["at_s"] == s.time_s
            and abs(r["depth_mm"] - s.target_mm) < 1.0e-9
            and cut["canal_c"] <= r["canal_c"]
            and cut["surface_c"] <= r["surface_c"]
            and r["stop"]["vapor_j"] <= r["end"]["vapor_j"]
        ):
            raise ValueError("Lost branch or peak")
        for label in ("stop", "end"):
            balance(r[label], s.heat_j * cfg.heat_scale, cfg)
        for k in ("chips_j", "tool_j", "input_j"):
            if r["stop"][k] != r["end"][k]:
                raise ValueError("Cut continued past the stop")
        for q, t in ((cut, s.time_s), (r, s.time_s + POST)):
            if not (
                0 <= q["above_47_s"] <= q["above_43_s"] <= t + 1.0e-9
                and 0 <= q["peak_s"] <= t + 1.0e-9
                and q["last_c"] <= q["canal_c"]
            ):
                raise ValueError("Invalid canal readings")
            for threshold in (43, 47):
                length = q[f"above_{threshold}_s"]
                if (
                    q[f"open_{threshold}"] != (q["last_c"] > threshold)
                    or (q["canal_c"] <= threshold and length > 0)
                    or cut[f"above_{threshold}_s"] > length
                ):
                    raise ValueError("Invalid exceedance")
            if case.control and q["canal_c"] != cfg.initial_c:
                raise ValueError("Unheated specimen warmed")


def identify(wall, archive):
    """Bind the device-independent heat solve to its geometry and film evidence."""
    if len(archive) != len(list(work.streams())):
        raise ValueError("Expected the eight matched mechanical records")
    for r, c in zip(archive, work.streams(), strict=True):
        if (r["engine"], r["task"]) != work.SECOND or (
            r["burr"],
            r["n"],
            r["controller_ms"],
        ) != c:
            raise ValueError("Incompatible mechanical record")
    src = Path(dh.__file__)
    return dict(
        engine=work.SECOND[0],
        task=work.SECOND[1],
        sources=digest(archive),
        film=fingerprint(wall),
        cooling_s=POST,
        thermal_solver=sha256(
            src.read_bytes() + src.with_suffix(".cpp").read_bytes()
        ).hexdigest(),
    )


def archive_map(records):
    return {c: r for c, r in zip(work.streams(), records, strict=True)}


def stops(meta):
    return tuple(Crossing(**r) for r in meta["stops"])


def read(path, c, profile, cfg, archive):
    packet = json.loads(path.read_text())
    if (
        packet["profile"] != profile
        or packet["case"] != asdict(c)
        or packet["config"] != asdict(cfg)
    ):
        raise ValueError(f"Incompatible configuration in {c.label}")
    records = packet["branches"]
    if packet["digest"] != digest(records):
        raise ValueError(f"Incomplete record for {c.label}")
    verify(stops(archive), c, cfg, records)
    return records


def family(folder, source, profile, records, wall, cases, workers=1, *, check_only):
    if workers not in (1, 2):
        raise ValueError("Use one or two CPU workers")
    results = {}
    for key, group in groupby(cases, key=lambda c: c.stream):
        batch = list(group)
        info = records[key]
        path = source / (work.label(*key) + ".npz")
        todo = [c for c in batch if not (folder / (c.label + ".json")).exists()]
        if todo and check_only:
            raise FileNotFoundError("Missing " + todo[0].label)
        if todo:
            tape = Tape.load(path)
            if digest(work.check(tape, key)) != digest(info):
                raise ValueError("Unexpected mechanical tape")

            def run(c):
                cfg = prescribe(c, wall)
                result = solve(tape, c, cfg)
                verify(tape.stops, c, cfg, result)
                payload = dict(
                    profile=profile,
                    case=asdict(c),
                    config=asdict(cfg),
                    digest=digest(result),
                    branches=result,
                )
                dest = folder / (c.label + ".json")
                temp = dest.with_suffix(".tmp")
                temp.write_text(json.dumps(payload, allow_nan=False) + "\n")
                temp.replace(dest)
                print("done", c.label, flush=True)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(run, todo))
            del tape
        for c in batch:
            results[c] = read(
                folder / (c.label + ".json"), c, profile, prescribe(c, wall), info
            )
    return results


def collect(folder, source, wall, archive, workers, *, check_only):
    profile = identify(wall, archive)
    records = archive_map(archive)

    def consume(order):
        return family(
            folder,
            source,
            profile,
            records,
            wall,
            order,
            workers,
            check_only=check_only,
        )

    main = consume(primary())
    chosen = selection(main)
    more = consume(refine(chosen))
    print("verified", len(main), len(chosen), len(more), flush=True)
    return dict(
        profile=profile,
        selected=[x.label for x in chosen],
        rows=[dict(case=asdict(c), branches=rows) for c, rows in (main | more).items()],
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Local per-condition records")
    p.add_argument(
        "source", type=Path, help="The eight local NPZ streams from drill_work"
    )
    p.add_argument("work", type=Path, help="Aggregated drill_work JSON")
    p.add_argument("film", type=Path, help="Independent drill_film JSON")
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    p.add_argument(
        "--out", type=Path, help="Collect a complete run without starting new cases"
    )
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    result = collect(
        args.folder,
        args.source,
        read_film(args.film),
        json.loads(args.work.read_text()),
        args.workers,
        check_only=bool(args.out),
    )
    if args.out:
        args.out.write_text(
            json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    main()
