"""Post-design pressure hold comparison and observability audit for l4-bleed/1."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path

from drillbench.studio.bleed import FLOW_STEP, Observation, hydrate, reference
from drillbench.studio.hydraulics import head_mmhg, Bleeding, Circuit, Supply
from drillbench.studio.perfusion import PRESSURE
from drillbench.studio.wet import irrigate
from drillbench.studio.wound import Lesion

from .bleed_study import Case, SOURCES, audit, design, fingerprint

RESISTANCE = Circuit().r_in
RULE = "reservoir-feedback/1"
STEP_S = 0.1
CEILING = 35.0
SLOPE = 0.48


class Hold:
    """Compensate suction with the reservoir. No access to the source or flow."""

    def __init__(self):
        self.target = 24.0
        self.mouth = reference("sweep", vacuum=-20.0)
        self.since = None

    def __call__(self, observation):
        p = observation.pressure_mmhg
        if p is None or not math.isfinite(p):
            raise ValueError("Pressure hold requires a pressure sensor")
        r, g, _ = observation.transmission_rgb
        red = g < 0.9 * r
        if red:
            self.target = min(CEILING, self.target + 4.0 * STEP_S)
        if not red or self.target < CEILING:
            self.since = None
        elif self.since is None:
            self.since = observation.time_s
        request = (
            self.since is not None and observation.time_s - self.since >= 3.0 - 1.0e-9
        )
        goal = observation.height_cm + (self.target - p) / SLOPE
        return replace(
            self.mouth(observation),
            height_cm=min(100.0, max(0.0, goal)),
            hemostasis=request,
        )


@dataclass(frozen=True, slots=True)
class Supplement(Case):
    policy: str = RULE

    @property
    def key(self):
        return f"hold-{self.pressure}-20"


def supplements():
    for p in SOURCES:
        yield Supplement(p, -20.0, sensor=True, respond=True)


def main_actions(trace):
    """Actions were taken on the preceding sample. The first is initialization."""
    commands = [row["action"] for row in trace[1:]]
    if "terminal_action" in trace[-1]:
        commands.append(trace[-1]["terminal_action"])
    return commands


def estimate(o):
    return head_mmhg(o.height_cm) - RESISTANCE * o.inlet_ml_min


def closed_head(height, resistance, pressure, conductance):
    return (
        Circuit(r_out=resistance)
        .steady(Supply(height), Bleeding(pressure, conductance))
        .pressure_mmhg
    )


def threshold_height(resistance, pressure, conductance):
    """Open portal, no suction, worst positive blood head at the marker."""
    blood = Bleeding(pressure, conductance).flows(PRESSURE)[0]
    return (PRESSURE + RESISTANCE * (PRESSURE / resistance - blood)) / head_mmhg(1.0)


def diagnostic(root, version):
    pairs = {}
    n = 0
    max_error = 0.0
    for case in design():
        row = json.loads((root / (case.key + ".json")).read_text())
        result = audit(row, case, version)
        if not case.sensor:
            for sample in row["trace"]:
                obs = Observation(**sample["observation"])
                max_error = max(max_error, abs(estimate(obs) - sample["pressure_mmhg"]))
                n += 1
        if case.respond:
            pairs[case.pressure, case.sensor] = (main_actions(row["trace"]), result)
    check = []
    for pressure in SOURCES:
        a, x = pairs[pressure, False]
        b, y = pairs[pressure, True]
        check.append(
            dict(
                source_mmhg=pressure,
                commands=[len(a), len(b)],
                actions_match=a == b,
                trajectories_match=x["trace_digest"] == y["trace_digest"],
                max_mmhg=max(x["max_pressure_mmhg"], y["max_pressure_mmhg"]),
            )
        )
    bound = RESISTANCE * FLOW_STEP / 2
    if max_error > bound + 1.0e-8:
        raise RuntimeError("Pressure reconstruction exceeds flow quantisation")
    return dict(
        sensor_pairs=check,
        samples_without_pressure=n,
        maximum_reconstruction_error_mmhg=max_error,
        rounding_bound_mmhg=bound,
        fixed_feedback_ceiling_mmhg=closed_head(60.0, 0.1422, 49.1, 0.3),
        illustrative_open_portal_limit_cm=threshold_height(0.463, 49.1, 0.3),
    )


def run(root, version, collect):
    root.mkdir(parents=True, exist_ok=True)
    tape = None
    values = []
    for case in supplements():
        path = root / (case.key + ".json")
        if not path.exists() and not collect:
            if tape is None:
                tape = irrigate(capture=False)
            print("start", case.key, flush=True)
            episode = hydrate(
                tape, Hold(), sensor=True, lesion=Lesion(case.pressure), verify=True
            )
            row = dict(
                case=asdict(case),
                version=version,
                summary=episode.summary,
                trace=episode.trace,
            )
            audit(row, case, version)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
        row = json.loads(path.read_text())
        s = audit(row, case, version)
        obs = [Observation(**r["observation"]) for r in row["trace"]]
        commands = main_actions(row["trace"])
        policy = Hold()
        expected = [asdict(policy(o)) for o in obs[: len(commands)]]
        if json.loads(json.dumps(expected)) != commands:
            raise RuntimeError("Cannot replay logged commands")
        values.append(
            dict(
                case=asdict(case),
                summary=s,
                peak_height_cm=max(o.height_cm for o in obs),
                peak_target_mmhg=policy.target,
            )
        )
        print(
            "done",
            case.key,
            s["blood_ml"],
            s["combined_end_floor"],
            s["max_pressure_mmhg"],
            s["hemostasis_s"],
            flush=True,
        )
    return values


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--original", type=Path, help="Completed 35-run clock histories")
    p.add_argument("--out", type=Path)
    opts = p.parse_args()
    if bool(opts.out) != bool(opts.original):
        p.error("Give both --original and --out to publish")
    base = fingerprint()
    version = dict(
        engine_design=base, policy=sha256(Path(__file__).read_bytes()).hexdigest()
    )
    data = run(opts.root, version, opts.out is not None)
    if opts.out:
        report = diagnostic(opts.original, base)
        with opts.out.open("x") as f:
            json.dump(
                dict(version=version, observability=report, trials=data),
                f,
                allow_nan=False,
                indent=2,
            )
            f.write("\n")


if __name__ == "__main__":
    main()
