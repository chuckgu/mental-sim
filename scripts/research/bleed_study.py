"""Reproduce the synthetic pressure challenge and retain 10 Hz private scoring traces.

The fixed setting sweep is a sensitivity study, not an assigned action label.
Only observations cross the callback. Controller-independent state below is
for evaluation after an episode, never a policy input.
"""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from drillbench.studio.bleed import hydrate, reference, Lesion, interval, GREEN
from drillbench.studio.hydraulics import Circuit
from drillbench.studio.perfusion import TASK
from drillbench.studio.pressure_flow import ENGINE
from drillbench.studio.wet import Experiment, irrigate

VACUUM = (None, 0.0, -20.0, -40.0, -80.0, -120.0)
SOURCES = (28.0, 8.3, 49.1)


@dataclass(frozen=True, slots=True)
class Case:
    pressure: float
    vacuum: float | None
    sensor: bool = False
    respond: bool = False
    path: str = "sweep"
    compliance: float = 0.1
    k: float = 0.0001
    repeat: int = 0

    @property
    def key(self):
        v = "shut" if self.vacuum is None else f"open{abs(int(self.vacuum))}"
        control = "rgb" if self.respond else "fixed"
        return f"{self.path}-{control}-{int(self.sensor)}-{self.pressure}-{v}-c{self.compliance}-k{self.k}-r{self.repeat}"


def design():
    for p in SOURCES:
        for vacuum in VACUUM:
            yield Case(p, vacuum)
        for sensor in (False, True):
            yield Case(p, -40.0, sensor=sensor, respond=True)
    for cap in (0.03, 0.3):
        yield Case(28.0, -40.0, compliance=cap)
    for k in (0.00003, 0.0003):
        yield Case(28.0, -40.0, k=k)
    yield Case(28.0, -40.0, repeat=1)
    for v in VACUUM:
        yield Case(28.0, v, path="narrow")


def fingerprint():
    root = Path(__file__).resolve().parents[2]
    h = sha256()
    for key in (
        "bleed",
        "perfusion",
        "pressure_flow",
        "hydraulics",
        "blood",
        "blood_optics",
        "wound",
        "wet",
        "bath",
        "visibility",
        "turbidity",
        "capacity",
        "particles",
        "suspension",
        "reflection",
        "mixture",
        "cannula",
        "lavage",
        "outlet",
        "cloud",
        "sweep",
        "lamina",
        "saline",
        "current",
        "momentum",
    ):
        h.update((root / "drillbench" / "studio" / (key + ".py")).read_bytes())
    return h.hexdigest()


def audit(row, case, version):
    s = row["summary"]
    if (
        row["case"] != asdict(case)
        or row["version"] != version
        or s["task"] != TASK
        or s["engine"] != ENGINE
        or s["sensor"] != case.sensor
        or s["lesion"] != asdict(Lesion(case.pressure, case.k))
        or s["circuit"] != asdict(Circuit(compliance=case.compliance))
        or s["failure"] not in (None, "air_ingress", "tool_collision")
        or not math.isclose(
            s["blood_ml"],
            s["blood"]["wall_ml"] + s["blood"]["vein_ml"],
            rel_tol=1e-6,
            abs_tol=1e-15,
        )
        or max(
            s["max_material_relative"],
            s["max_flow_relative"],
            s["relative_flow"],
            s["blood"]["relative"],
            s["blood"]["volume_error"],
            s["blood"]["dose_error"],
        )
        > 1e-6
    ):
        raise ValueError("Inconsistent pressure study " + case.key)
    trace = row["trace"]
    stamps = [r["time_s"] for r in trace]
    if (
        len(trace) != s["samples"]
        or any(abs(t - i / 10) > 1e-8 for i, t in enumerate(stamps[:-1]))
        or stamps[-1] != s["time_s"]
    ):
        raise ValueError("Incomplete observation clock")
    for r in trace:
        o = r["observation"]
        if (o["pressure_mmhg"] is not None) != case.sensor or o[
            "transmission_rgb"
        ] != r["field"]["combined"]:
            raise ValueError("Inconsistent observer")
    if not s["failure"]:
        for key in ("dust", "blood", "combined"):
            v = [r["floor"][key][GREEN] if r["floor"] else None for r in trace]
            if (
                interval(stamps, v, s["off_s"], s["cleared_s"])
                != s[key + "_recovery_s"]
            ):
                raise ValueError("Disagreement with stored sight trace")
    if (
        not case.respond
        and not s["failure"]
        and (not s["cut_complete"] or s["pause_s"])
    ):
        raise ValueError("Changed fixed cutting record")
    return s


def generate(root, version, cases):
    root.mkdir(exist_ok=True, parents=True)
    tapes = {}
    for i, c in enumerate(cases, 1):
        file = root / (c.key + ".json")
        if file.exists():
            audit(json.loads(file.read_text()), c, version)
            continue
        if c.path not in tapes:
            tapes[c.path] = irrigate(
                Experiment(width=3.0 if c.path == "sweep" else 0.0), capture=False
            )
        tape = tapes[c.path]
        print(i, len(cases), "start", c.key, flush=True)
        run = hydrate(
            tape,
            reference(c.path, vacuum=c.vacuum, respond=c.respond),
            sensor=c.sensor,
            lesion=Lesion(c.pressure, k=c.k),
            circuit=Circuit(compliance=c.compliance),
            verify=True,
        )
        row = dict(
            version=version, case=asdict(c), summary=run.summary, trace=run.trace
        )
        s = audit(row, c, version)
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(file)
        print(
            i,
            len(cases),
            "done",
            c.key,
            s["failure"],
            s["dust_recovery_s"],
            s["combined_recovery_s"],
            s["blood_ml"],
            s["hemostasis_s"],
            round(s["wall_s"], 2),
            flush=True,
        )


def summarize(root, version, cases, out):
    results = []
    prior = None
    for c in cases:
        row = json.loads((root / (c.key + ".json")).read_text())
        s = audit(row, c, version)
        if c == Case(28.0, -40.0):
            prior = s["trace_digest"]
        if c.repeat and prior != s["trace_digest"]:
            raise RuntimeError("Repeated episode diverged")
        results.append(dict(case=asdict(c), summary=s))
    with out.open("x") as f:
        json.dump(dict(version=version, trials=results), f, allow_nan=False, indent=2)
        f.write("\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--only", choices=[c.key for c in design()])
    opts = p.parse_args()
    version = fingerprint()
    cases = list(design())
    if opts.out:
        if opts.only:
            p.error("Summaries require the complete design")
        summarize(opts.root, version, cases, opts.out)
    else:
        generate(
            opts.root,
            version,
            [c for c in cases if not opts.only or c.key == opts.only],
        )


if __name__ == "__main__":
    main()
