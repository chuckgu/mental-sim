"""Prespecified RF trials. One documented supply change, four resolution pairs.

A policy knows its power schedule and pressure command. Its final decision
uses only the public views after releasing pressure. It never sees the hidden
gap, incision state, temperature or P=0 conductance.
"""

from argparse import ArgumentParser
from collections import deque
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

from drillbench.engine import wp
from drillbench.studio import bipolar as pilot
from drillbench.studio.field_view import unpack, dark_fraction
from drillbench.studio.rf_task import Command, Observation, pressure_report, start
from drillbench.studio.rf_window import Parameters, ENGINE
from drillbench.studio.rf_media import FAT_S_M
from drillbench.studio.window import prepare
from drillbench.studio.probe_path import refine
from .occult_area import Bounds, VALID
from .occult_fit import frozen
from .wash_runner import digest
from .laminotomy_study import sources

PROTOCOL = "submerged-release/1-190V-command-reference"
PRIOR_SOURCE = "2fecc1abe0f5cd9c5d268cd9c0f8474cb5bdf8e1d4c3f1d0fae00cb4e139a2c7"
PRIOR_DIGEST = "cf3c37c99143b853ad76633ce6484d62a816f1560096f0a8863c621c9038db31"
PRIOR_COUNT = 19
PATTERNS = {
    "single": (0, 1, 2),
    "three": (0, 4, 8),
    "short": (0,),
    "long": tuple(range(10)),
}
LIMITS = Bounds(64, 322)


@dataclass(frozen=True, slots=True)
class Case:
    key: str
    n: int = 3
    shape: str = "split"
    depth_mm: float = 0.88
    pattern: str = "single"
    watts: int = 20
    cut: bool = True
    second: bool = True
    gap_mm: float = 4 / 3
    saline_c: float = 25.0
    height_cm: int = 50
    fat_s_m: float = FAT_S_M

    @property
    def label(self):
        return f"{self.key}-{self.n}"

    @property
    def scheduled_j(self):
        return len(PATTERNS[self.pattern]) * self.watts * (1 + int(self.second)) / 10.0


def design():
    paired = (
        Case("base"),
        Case("wet", depth_mm=0.0),
        Case("three", pattern="three"),
        Case("long", pattern="long"),
    )
    yield from paired
    yield Case("off", watts=0)
    yield Case("intact-off", watts=0, cut=False)
    yield Case("intact", cut=False)
    yield Case("first", second=False)
    yield Case("middle", depth_mm=0.44)
    yield Case("coax", shape="coaxial")
    yield Case("coax-wet", shape="coaxial", depth_mm=0.0)
    yield Case("short", pattern="short")
    yield Case("long-wet", pattern="long", depth_mm=0.0)
    for watts in (10, 40):
        yield Case(f"power-{watts}", watts=watts)
    for pattern in ("single", "long"):
        for height in (30, 70):
            yield Case(f"{pattern}-height-{height}", pattern=pattern, height_cm=height)
        for name, dist in (("near", 2 / 3), ("far", 2.0)):
            yield Case(f"{pattern}-{name}", pattern=pattern, gap_mm=dist)
    for saline in (20.0, 32.0):
        yield Case(f"saline-{int(saline)}", pattern="long", saline_c=saline)
    for sigma in (0.025, 0.078):
        yield Case(f"fat-{round(sigma * 1000)}", pattern="long", fat_s_m=sigma)
    for c in paired:
        yield replace(c, n=6)


class Policy:
    def __init__(self, c, rule):
        if rule != LIMITS or VALID != 540:
            raise ValueError("Use the published spatial development rule")
        self.rule = rule
        self.frames = deque(maxlen=4)
        self.depth = c.depth_mm
        self.schedule = PATTERNS[c.pattern]
        self.watts = c.watts
        self.second = c.second
        self.height = c.height_cm
        self.k = 0

    def __call__(self, o):
        k = self.k
        if k > 110 or abs(k / 10 - o.time_s) > 1e-8:
            raise ValueError("Missing public RF frame")
        if k > 40 and (
            o.irrigation or o.vacuum_mmhg is not None or o.station != "lift"
        ):
            raise ValueError("The 7 s examination requires withdrawal and closed lines")
        self.k += 1
        self.frames.append(o.view)
        if k == 110:
            return pressure_report(self.rule, self.frames)
        goal = "first" if k < 11 else "second" if k < 30 else "lift"
        tick = k - 1 if k < 11 else k - 20
        active = (
            goal == "first" or goal == "second" and self.second
        ) and tick in self.schedule
        if active and (o.station != goal or o.closure_mm != self.depth):
            raise ValueError("Did not reach the prescribed contact before the pulse")
        return Command(
            target=goal,
            power_w=self.watts if active else 0,
            height_cm=self.height,
            irrigation=k < 40,
            closure_mm=self.depth if goal != "lift" else 0.0,
        )


def reduce_trace(rows):
    if not rows:
        raise ValueError("Missing RF observations")

    def first(test):
        return next((r["time_s"] for r in rows if test(r)), None)

    return dict(
        first_rim_s=[first(lambda r: r["front_mm"][j] > 0) for j in (0, 1)],
        below_limit_s=first(lambda r: r["latent_bleed_ml_min"] <= pilot.DRY_LIMIT),
        rise_1s_c=next(
            (r["epidural_rise_c"] for r in rows if abs(r["time_s"] - 1.1) < 1e-9), None
        ),
        final_dark_cells=[
            round(VALID * dark_fraction(unpack(r["view"]))) for r in rows[-4:]
        ],
    )


def profile():
    root = Path(__file__).resolve().parents[2]
    data = sources("scripts.research.rf_study")
    for name in (
        "drillbench/studio/rf_stencil.cpp",
        "drillbench/layers/step.cpp",
        "benchmarks/occult_development.json",
    ):
        data[name] = (root / name).read_bytes()
    return dict(
        protocol=PROTOCOL,
        engine=ENGINE,
        task=pilot.TASK,
        rule=asdict(frozen()),
        source=digest({k: sha256(v).hexdigest() for k, v in data.items()}),
        device=wp.get_device().name,
        warp=wp.__version__,
    )


def run(access, c, rule):
    setting = Parameters(
        shape=c.shape, gap_mm=c.gap_mm, saline_c=c.saline_c, fat_s_m=c.fat_s_m
    )
    policy = Policy(c, rule)
    before = perf_counter()
    e = start(access, setting=setting, height_cm=c.height_cm, cut=c.cut)
    while not e.done:
        e.step(policy(e.observe()))
    summary = e.follow()
    seconds = perf_counter() - before
    current = e.window.transfer
    return dict(
        case=asdict(c),
        readout=reduce_trace(e.log),
        summary=summary,
        trace=e.log,
        trace_digest=digest(e.log),
        wall_s=seconds,
        current_s=current.wall_s,
        updates=current.history,
        updates_digest=digest(current.history),
    )


def power_record(c, updates, until_s):
    """Power history from the policy clock and the native impedance updates."""
    from drillbench.studio.rf_exchange import delivered

    requested = actual = tissue = seconds = peak = 0.0
    maximum = None
    clipped = []
    pulses = []
    if c.watts:
        for origin in (1, 20) if c.second else (1,):
            for tick in PATTERNS[c.pattern]:
                t = (origin + tick) / 10
                if t >= until_s - 1.0e-9:
                    break
                end = min(until_s, (origin + tick + 1) / 10)
                if pulses and pulses[-1][1] == t:
                    pulses[-1][1] = end
                else:
                    pulses.append([t, end])
    i = 0
    for onset, stop in pulses:
        requested += (stop - onset) * c.watts
        if i >= len(updates) or abs(updates[i][0] - onset) > 1e-9:
            raise ValueError("Missing electrical solution at turn-on")
        while i < len(updates) and updates[i][0] < stop - 1e-9:
            t, share, r, _ = updates[i]
            i += 1
            end = min(stop, updates[i][0]) if i < len(updates) else stop
            span = end - t
            if not (0 < span <= 0.020000001 and 0 <= share <= 1):
                raise ValueError("Missing or reversed electrical update")
            p = delivered(c.watts, r)
            maximum = max(maximum or 0.0, r)
            peak = max(peak, math.sqrt(2 * p * r))
            if p < c.watts:
                clipped.append([t, end, r])
                seconds += span
            actual += p * span
            tissue += p * span * share
    if i < len(updates) and updates[i][0] < until_s - 1.0e-9:
        raise ValueError("Unexpected solve between pulses")
    return dict(
        commanded_j=requested,
        delivered_j=actual,
        tissue_j=tissue,
        max_ohm=maximum,
        peak_v=peak,
        limited_s=seconds,
        limited=clipped,
    )


def _same(x, y):
    if not math.isclose(x, y, rel_tol=1.0e-9, abs_tol=1.0e-8):
        raise ValueError(f"Inconsistent RF ledger {x} vs {y}")


def audit(c, row, rule):
    log = row["trace"]
    updates = row["updates"]
    s = row["summary"]
    d = s["decision"]
    z = s["final"]
    if (
        c != Case(**row["case"])
        or digest(log) != row["trace_digest"]
        or digest(updates) != row["updates_digest"]
        or reduce_trace(log) != row["readout"]
        or s["engine"] != ENGINE
        or s["task"] != pilot.TASK
        or s["preparation"]["gaps"] != 2 * int(c.cut)
        or not log
    ):
        raise ValueError("Incompatible RF experiment or changed trace")
    _same(s["preparation"]["time_s"], 3.5)
    policy = Policy(c, rule)
    last = None
    joules = 0.0
    for i, r in enumerate(log):
        if i:
            if not isinstance(last, Command) or asdict(last) != r["action"]:
                raise ValueError("Action could not be reproduced")
            period = r["time_s"] - log[i - 1]["time_s"]
            if not -1.0e-10 <= period <= 0.1 + 1e-10:
                raise ValueError("Bad decision interval")
            joules += last.power_w * min(0.001 * last.pulse_ms, period)
        power = power_record(c, updates, r["time_s"])
        _same(power["commanded_j"], joules)
        _same(r["electrical_j"], power["delivered_j"])
        if i == len(log) - 1 and s["stop_reason"] == "air_ingress":
            break
        a = r["action"] or {}
        o = Observation(
            r["time_s"],
            tuple(r["tip_mm"]),
            r["station"],
            r["height_cm"],
            a.get("irrigation", True),
            a.get("vacuum_mmhg"),
            tuple(r["transmission_rgb"]),
            unpack(r["view"]),
            r["closure_mm"],
            r["shape"],
        )
        last = policy(o)
    _same(s["report_s"], log[-1]["time_s"])
    if s["stop_reason"] == "finish":
        if (
            len(log) != 111
            or not isinstance(last, pilot.Finish)
            or s["finish"] != last.status
            or log[-1]["station"] != "lift"
        ):
            raise ValueError("Inconsistent four-frame judgement")
        _same(joules, c.scheduled_j)
    elif s["stop_reason"] != "air_ingress" or s["finish"] != "unchecked":
        raise ValueError("Unexpected termination")
    supply = power_record(c, updates, s["report_s"])
    joules = supply["delivered_j"]
    _same(d["energy"]["tissue_j"], supply["tissue_j"])
    _same(d["latent_bleed_ml_min"], log[-1]["latent_bleed_ml_min"])
    marks = pilot.score(
        s["finish"], d["latent_bleed_ml_min"], log[-1]["station"] == "lift"
    )
    result = pilot.assess(d, z, s["stop_reason"])
    if (
        any(d[k] != v for k, v in marks.items())
        or any(s[k] != v for k, v in result.items())
        or z["nerve_dose"] < d["nerve_dose"]
        or z["latent_bleed_ml_min"] > d["latent_bleed_ml_min"] + 1.0e-10
        or len(updates) != z["current"]["evaluations"]
    ):
        raise ValueError("Outcome or cooling state changed")
    for t, clock in (
        (d, s["report_s"]),
        (z, s["report_s"] + pilot.COOLING_S * s["followed"]),
    ):
        water = t["hydraulics"]
        e = t["energy"]
        amp = t["current"]
        _same(t["thermal_s"], clock)
        _same(water["time_s"], clock + 3.5)
        _same(t["electrical_j"], joules)
        _same(e["tissue_j"] + e["saline_j"] + e["csf_j"], joules)
        _same(
            e["tissue_j"],
            sum(
                amp[f"{k}_j"]
                for k in ("ligament", "vessel", "fat", "dura", "bone", "nerve")
            ),
        )
        _same(t["powered_s"], sum(t["site_time_s"]))
        if (
            t["exposure"] != (t["nerve_dose"] >= 1.0)
            or t["heat_error"] > 1.0e-6
            or amp["error"] > 1.0e-7
            or amp["electrical_pitch_mm"] != 1 / 12
            or max(
                water[k]
                for k in (
                    "blood_error",
                    "water_error",
                    "volume_error",
                    "supply_error",
                    "network_balance",
                )
            )
            > 1.0e-6
            or not c.cut
            and (water["blood_ml"] or t["latent_bleed_ml_min"])
            or not c.watts
            and (t["nerve_dose"] or updates or t["omega_tissue_mm3"])
        ):
            raise ValueError("Unbalanced RF, hydraulic, thermal or sham result")


def _write(path, data):
    if path.exists():
        raise FileExistsError(path.name)
    stage = path.with_suffix(".part")
    stage.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def collect(folder, version, c, rule):
    saved = json.loads((folder / (c.label + ".json")).read_text())
    if saved["profile"] != version:
        raise ValueError("Do not mix RF builds")
    row = saved["trial"]
    audit(c, row, rule)
    out = {k: v for k, v in row.items() if k not in ("trace", "updates")}
    out["supply"] = power_record(c, row["updates"], row["summary"]["report_s"])
    out["source"] = version["source"]
    return out


def originals(folder, version, rule):
    """Only the 19 pre-amendment trials, for which the limiter never engages."""
    plan = list(design())[:PRIOR_COUNT]
    previous = dict(version, protocol="submerged-release/1", source=PRIOR_SOURCE)
    old = [collect(folder, previous, c, rule) for c in plan]
    key = [
        [c.label, r["trace_digest"], r["updates_digest"]]
        for c, r in zip(plan, old, strict=True)
    ]
    if digest(key) != PRIOR_DIGEST or any(r["supply"]["limited"] for r in old):
        raise ValueError("Changed or voltage-limited pre-amendment record")
    return old


def confirm(original, rerun):
    keys = ("trace_digest", "updates_digest")
    if (
        any(original[k] != rerun[k] for k in keys)
        or original["supply"] != rerun["supply"]
    ):
        raise ValueError("Base replay disagrees with original trace or source")
    return {k: rerun[k] for k in keys}


def study(folder, *, out=None, grids=(3, 6), before_limit=None):
    version = profile()
    rule = frozen()
    plan = list(design())
    if (out or before_limit is not None) and set(grids) != {3, 6}:
        raise ValueError("Publish the complete plan only")
    folder.mkdir(exist_ok=True, parents=True)
    cache = {}
    public = []
    old = originals(before_limit, version, rule) if before_limit is not None else []
    replay = None
    for i, c in enumerate(plan, 1):
        if c.n not in grids:
            continue
        if 1 < i <= len(old):
            public.append(old[i - 1])
            continue
        path = folder / (c.label + ".json")
        if not out and not path.exists():
            print("start", i, len(plan), c.label, flush=True)
            if 3 not in cache:
                cache[3] = prepare()
            if c.n not in cache:
                cache[c.n] = refine(cache[3])
            row = run(cache[c.n], c, rule)
            _write(path, dict(profile=version, trial=row))
        a = collect(folder, version, c, rule)
        if i == 1 and old:
            replay = confirm(old[0], a)
            print("base replay agreed", replay, flush=True)
            a = old[0]
        public.append(a)
        print(
            "checked",
            i,
            len(plan),
            c.label,
            a["summary"]["finish"],
            round(a["wall_s"], 2),
            flush=True,
        )
    if out:
        _write(
            out,
            dict(
                profile=version, rows=public, prior_count=len(old), base_replay=replay
            ),
        )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--before-limit",
        type=Path,
        help="Pinned original prefix, kept in a separate directory",
    )
    p.add_argument("--grids", type=int, choices=(3, 6), nargs="+", default=(3, 6))
    a = p.parse_args()
    study(a.folder, out=a.out, grids=a.grids, before_limit=a.before_limit)


if __name__ == "__main__":
    main()
