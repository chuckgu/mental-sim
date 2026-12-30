"""Generate the predeclared masked bleeding study with private 10 Hz clocks.

No sharing across fixtures or instruments. A new policy may reuse the
fixed-height trajectory only if it independently reconstructs every action
including the terminal decision. Compute both 23 s alternatives in readback.
"""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from drillbench.studio import occult, field_view
from drillbench.studio.wet import irrigate
from . import (
    bleed_study,
    occult_policy,
    occult_area,
    occult_fit,
    occult_dust,
    pressure_hold,
)
from .occult_policy import Fixture, Policy, POLICIES, PRIMARY_S, fixtures
from .wash_runner import digest
from .wash_series import profile as carrier_profile


@dataclass(frozen=True, slots=True)
class Arm:
    fixture: Fixture
    strategy: str
    wait: bool = False

    @property
    def label(self):
        return (
            f"{self.fixture.label}-{self.strategy}-{'wait' if self.wait else 'release'}"
        )

    def policy(self):
        return Policy(self.strategy, "wait" if self.wait else "release")


def design():
    for case in fixtures():
        for strategy in POLICIES:
            yield Arm(case, strategy)
        yield Arm(case, "fixed50", True)


def profile():
    base = carrier_profile()
    return dict(
        engine=occult.ENGINE,
        task=occult.TASK,
        development=occult_fit.FROZEN_SHA256,
        version=bleed_study.fingerprint(),
        carrier=base["source"],
        warp=base["warp"],
        device=base["device"],
        files={
            m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (
                occult,
                field_view,
                occult_policy,
                occult_area,
                occult_fit,
                occult_dust,
                pressure_hold,
            )
        },
    )


def observe(r, mode):
    """Rebuild the policy view from the same tick's plant and actuator state."""
    a = r["action"]
    params = (
        r["time_s"],
        tuple(r["field"]["combined"]),
        tuple(r["mouth_mm"]),
        r["height_cm"],
        a["irrigation"],
        a["valve"],
        a["vacuum_mmhg"],
    )
    pixels = r["observation"].get("view")
    view = field_view.unpack(pixels)
    counts = field_view.COUNTS
    reconstructed = (
        np.average(view.reshape((-1, 3)), axis=0, weights=counts.ravel()) / 255.0
    )
    if np.any(view[counts == 0]) or not np.allclose(
        reconstructed, params[1], atol=0.5 / 255.0 + 1.0e-7, rtol=0.0
    ):
        raise ValueError("Stored view disagrees with central transmission")
    if mode == "pressure":
        o = occult.Pressure(*params, r["pressure_mmhg"], view=view)
    elif mode == "rgb":
        o = occult.Observation(*params, view=view)
    else:
        raise ValueError("Unexpected comparison instrument")
    if digest(dict(asdict(o), view=pixels)) != digest(r["observation"]):
        raise ValueError("Inconsistent or privileged policy observation")
    return o


def public_digest(trace):
    return digest([r["observation"] for r in trace])


def matches(trace, policy):
    if not trace or digest(trace[0]["action"]) != digest(asdict(occult.Control())):
        return False
    for i, r in enumerate(trace):
        o = observe(r, policy.mode)
        if i == len(trace) - 1:
            if r["failed"] or o.time_s >= occult.DURATION_US / 1e6:
                return "terminal_action" not in r
            expected = r.get("terminal_action")
        elif r["failed"] or "terminal_action" in r:
            return False
        else:
            expected = trace[i + 1]["action"]
        action = policy(o)
        terminal = isinstance(action, occult.Finish) or action.hemostasis
        if terminal != (i == len(trace) - 1) or digest(expected) != digest(
            asdict(action)
        ):
            return False
    return True


def simulate(tape, arm):
    policy = arm.policy()
    env = occult.Entry(tape, scenario=arm.fixture.scenario(), mode=policy.mode)
    before = None
    while not env.done:
        o = env.observe()
        occult_dust.capture(env)
        if o.time_s == PRIMARY_S:
            before = env._measure()
        env.step(policy(o))
    return dict(trace=env.trace, before=before, final=env.result())


def read(folder, arm, version):
    obj = json.loads((folder / (arm.label + ".json")).read_text())
    record = obj["record"]
    if (
        obj["profile"] != version
        or obj["arm"] != asdict(arm)
        or digest(record) != obj["checksum"]
    ):
        raise ValueError(f"Unexpected version or changed run at {arm.label}")
    if not matches(record["trace"], arm.policy()):
        raise ValueError(f"Cannot reproduce commands at {arm.label}")
    key = obj["executed"]
    if key != arm.label:
        base = Arm(arm.fixture, "fixed50")
        if (
            key != base.label
            or arm.strategy not in ("colour50", "colour60")
            or arm.wait
        ):
            raise ValueError("Sharing across unmatched conditions")
        if read(folder, base, version)["checksum"] != obj["checksum"]:
            raise ValueError("Shared history differs from the original")
    return obj


def save(folder, version, arm, executed, record):
    dest = folder / (arm.label + ".json")
    body = dict(
        arm=asdict(arm),
        profile=version,
        executed=executed.label,
        record=record,
        checksum=digest(record),
    )
    temp = dest.with_suffix(".part")
    temp.write_text(json.dumps(body, allow_nan=False) + "\n")
    temp.replace(dest)
    return read(folder, arm, version)


def compute(folder, version, cases, *, independent=False):
    occult_fit.frozen()  # No benchmark generation until the development rule is published.
    folder.mkdir(parents=True, exist_ok=True)
    tape = None
    for i, arm in enumerate(cases, 1):
        if (folder / (arm.label + ".json")).exists():
            read(folder, arm, version)
            continue
        base = Arm(arm.fixture, "fixed50")
        if (
            not independent
            and arm.strategy in ("colour50", "colour60")
            and (folder / (base.label + ".json")).is_file()
        ):
            original = read(folder, base, version)
            if matches(original["record"]["trace"], arm.policy()):
                save(folder, version, arm, base, original["record"])
                print(i, "shared", arm.label, flush=True)
                continue
        print(i, "start", arm.label, flush=True)
        if tape is None:
            tape = irrigate(capture=False)
        result = simulate(tape, arm)
        save(folder, version, arm, arm, result)
        v = result["final"]
        print(
            i,
            "done",
            arm.label,
            v["stop_reason"],
            v["finish"],
            round(v["wall_s"], 2),
            flush=True,
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--only", choices=[a.label for a in design()])
    parser.add_argument(
        "--independent",
        action="store_true",
        help="Don't reuse fixed50 for new colour runs",
    )
    args = parser.parse_args()
    cases = [a for a in design() if not args.only or a.label == args.only]
    compute(args.folder, profile(), cases, independent=args.independent)


if __name__ == "__main__":
    main()
