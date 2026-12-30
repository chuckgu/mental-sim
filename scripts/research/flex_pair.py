"""Refine only the wet fixture's mechanical clock or close the line on the same path."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from drillbench.studio.contact_window import WindowTask
from drillbench.studio.lamina import Experiment, Lamina
from drillbench.studio.laminotomy import PLAN, Command
from drillbench.studio.live import Machine

from .flex_episode import CASES, profile, protocol
from .flex_plan import additions
from .laminotomy_study import sources
from .wash_runner import digest


def rig_command(a, control):
    if control.closed and isinstance(a, Command):
        return replace(a, water=replace(a.water, valve=False))
    return a


def interval(samples):
    """Cover the whole policy interval at either clock, including solver retries."""
    if not len(samples):
        return 0.0, 0.0
    t = samples["time_s"]
    s = samples[t.searchsorted(t[-1] - 0.1 + 1.0e-9) :]
    return float(np.average(s["load_n"], weights=s["dt_s"])), float(s["load_n"].max())


class Bench(WindowTask):
    def __init__(self, case, control, **settings):
        self.control = control
        super().__init__(case, **settings)

    def _machine(self, case):
        return Machine(
            Experiment(lamina=Lamina(thickness=case.thickness_mm)),
            start_mm=np.array(PLAN.start_mm) - self._shift,
            rpm=0.0,
            dt=self.control.period_us / 1.0e6,
        )

    def step(self, command):
        return super().step(rig_command(command, self.control))

    def _row(self, command):
        row = super()._row(command)
        row["load_n"], row["peak_n"] = interval(self.machine.tape.trial.samples)
        return row


def verify_pair(on, other, *, closed):
    """Return false on any command or achieved pose change in a valve contrast."""
    if len(on) != len(other):
        return False
    for a, b in zip(on, other, strict=True):
        x = a["command"]
        if closed:
            x = dict(x, water=dict(x["water"], valve=False))
        if x != b["command"] or a["time_s"] != b["time_s"]:
            return False
        if any(math.dist(a[k], b[k]) > 1.0e-8 for k in ("tip_mm", "mouth_mm")):
            return False
    return True


def instruments(base, changed):
    a, b = base["tissue"], changed["tissue"]

    def delta(k):
        return b[k] - a[k]

    first = (a["first_s"], b["first_s"])
    return dict(
        first_delta_ms=1000.0 * delta("first_s") if None not in first else None,
        changed_touch=(first[0] is None) != (first[1] is None),
        changed_verdict=base["verdict"] != changed["verdict"],
        opening_delta_mm2=changed["opened_mm2"] - base["opened_mm2"],
        contact_delta_ms=1000.0 * delta("contact_s"),
        peak_delta_mm=delta("peak_mm"),
        burr_delta_mn=1000.0 * delta("max_burr_n"),
        lip_delta_mn=1000.0 * delta("max_lip_n"),
        lift_delta_mn=1000.0 * delta("max_lift_n"),
        wet_delta=changed["peak_wet_cells"] - base["peak_wet_cells"],
        speed_delta_mm_s=changed["wet_speed_mm_s"] - base["wet_speed_mm_s"],
        image_delta=changed["changed_pixels"] - base["changed_pixels"],
    )


def paired(trials):
    comparisons = {}
    for c in additions():
        key = c.case + "-" + str(c.period_us if c.closed else 2000)
        a, b = trials[key], trials[c.key]
        if not a or not b:
            comparisons[c.key] = None
            continue
        item = instruments(a["summary"], b["summary"])
        item["same_poses_and_commands_except_valve"] = verify_pair(
            a["trace"], b["trace"], closed=c.closed
        )
        comparisons[c.key] = item
    return comparisons


def records(folder, reference, *, read_only):
    stamp = profile()
    stamp["code"] = digest(
        {
            k: sha256(v).hexdigest()
            for k, v in sources("scripts.research.flex_pair").items()
        }
    )
    stamp["controls"] = list(map(asdict, additions()))
    trials = {}
    base = None
    for name in CASES:
        row = json.loads((reference / (name + ".json")).read_text())
        p = row["profile"]
        if base is None:
            base = p
        if p != base or any(
            p[k] != stamp[k] for k in ("engine", "task", "cases", "warp", "device")
        ):
            raise ValueError("Expected paired reference, geometry, and device")
        trials[name + "-2000"] = row
    stamp["reference"] = base["code"]
    for c in additions():
        file = folder / (c.key + ".json")
        if not file.exists() and not read_only:
            print("start", c.key, flush=True)
            try:
                trial = protocol(c.case, build=lambda case: Bench(case, c))
            except (ArithmeticError, RuntimeError) as e:
                # Retain a failed numerical attempt. Do not retry selectively.
                trial = {"failed": type(e).__name__}
                print(type(e).__name__, e, flush=True)
            tmp = file.with_suffix(".part")
            tmp.write_text(json.dumps(dict(profile=stamp, **trial), allow_nan=False))
            tmp.rename(file)
        row = json.loads(file.read_text())
        if row["profile"] != stamp:
            raise ValueError("Incompatible coupled simulation")
        if c.closed and "trace" in row:
            if row["summary"]["tissue"]["max_lift_n"] or any(
                a["suction_ml_min"] or a["command"]["water"]["valve"]
                for a in row["trace"]
            ):
                raise ValueError("Closed control with active suction")
        trials[c.key] = row
        print(
            "done",
            c.key,
            row.get("failed", row.get("summary", {}).get("verdict")),
            flush=True,
        )
    failed = {}
    for key, row in trials.items():
        if "failed" in row:
            failed[key] = row["failed"]
            trials[key] = None
        elif row["summary"]["trace_digest"] != digest(row["trace"]):
            raise ValueError("Changed motion record")
    both = {}
    for period in (1000, 2000):
        entries = [
            trials[name + "-" + str(period)]
            for name in ("burr-dura", "burr-dura-blood")
        ]
        both[period] = None
        if all(entries):
            a, b = (e["summary"]["tissue"] for e in entries)
            both[period] = all(
                a[k] == b[k] for k in ("max_burr_n", "peak_mm", "contact_s")
            )
    return dict(
        profile=stamp,
        failures=failed,
        same_arm_with_blood=both,
        contrasts=paired(trials),
        records={k: t["summary"] for k, t in trials.items() if t},
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    result = records(args.folder, args.reference, read_only=args.out is not None)
    if args.out:
        args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
