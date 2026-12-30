"""Prespecified benchmarks of timing, geometry, pressure and residual dose.

Run in a single numerical build. Private checkpoints include lossless optical
observations. Publication uses only the aggregate measurements per simulation.
"""

from argparse import ArgumentParser
from dataclasses import dataclass, asdict, replace
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter


from drillbench.studio import bipolar
from drillbench.studio.bipolar import Action
from drillbench.studio.hemostasis import Setting
from drillbench.studio.thermometry import Electrode
from drillbench.studio.probe_path import refine
from drillbench.studio.window import prepare, PROBE
from .occult_policy import classify, red

PROTOCOL = "pressure-release-and-cooling/1"
GROUPS = ("reference", "controls", "uncertainty", "pressure", "distance", "inspection")
POLICIES = (
    "single",
    "split",
    "long",
    "off",
    "one",
    "watch",
    "off-check",
    "split-check",
)
NEAR = 2 / 3
BASE = 4 / 3
FAR = 2.0


@dataclass(frozen=True)
class Study:
    group: str
    protocol: str
    n: int = 3
    covered: bool = True
    cut: bool = True
    height_cm: int = 50
    share: float = 0.35
    gap_mm: float = BASE
    watts: int = 20

    def __post_init__(self):
        if (
            self.group not in GROUPS
            or self.protocol not in POLICIES
            or self.n not in (3, 6)
        ):
            raise ValueError("Unknown comparison, motion or grid")

    @property
    def label(self):
        cond = "covered" if self.covered else "wet"
        blade = "cut" if self.cut else "intact"
        return (
            f"{self.group}-{self.protocol}-{self.n}-{cond}-{blade}"
            f"-h{self.height_cm}-p{self.watts}-s{round(self.share * 100)}-d{round(3 * self.gap_mm)}"
        )

    def with_grid(self, n):
        return replace(self, n=n)


def design():
    for n in (3, 6):
        for cover, name in itertools.product(
            (True, False), ("single", "split", "long")
        ):
            yield Study("reference", name, n=n, covered=cover)
        for cut in (True, False):
            yield Study("controls", "off", n=n, cut=cut)
    yield Study("controls", "one")
    yield Study("controls", "single", cut=False)
    for name, cover in itertools.product(("single", "split"), (True, False)):
        for key, variants in (
            ("share", (0.2, 0.5)),
            ("gap_mm", (NEAR, FAR)),
            ("watts", (10, 40)),
        ):
            for x in variants:
                yield Study("uncertainty", name, covered=cover, **{key: x})
        for height, share in itertools.product((30, 70), (0.20, 0.35, 0.50)):
            yield Study("pressure", name, covered=cover, height_cm=height, share=share)
    for cover in (True, False):
        for gap in (NEAR, FAR):
            yield Study("distance", "long", covered=cover, gap_mm=gap)
        for gap in (NEAR, BASE, FAR):
            yield Study("inspection", "watch", covered=cover, gap_mm=gap)
        for name in ("off-check", "split-check"):
            yield Study("inspection", name, covered=cover)


class Protocol:
    """Observations alone determine the command. Fixed arms still report from colour."""

    def __init__(self, name, *, watts=20):
        if name not in POLICIES:
            raise ValueError("Unknown intervention")
        self.name = name
        self.power = watts
        self.tail = []

    def __call__(self, o):
        k = round(o.time_s * 10)
        self.tail = [*self.tail[-3:], o]
        name = self.name
        if k >= (70 if name in ("watch", "off-check", "split-check") else 40):
            return classify(self.tail)
        target = "first" if k < 10 else "second" if k < 27 else "lift"
        i = k if k < 10 else k - 17
        pulse = 100
        hot = False
        if target != "lift" and i >= 0:
            if name == "long":
                hot = True
            elif name == "single":
                hot = i == 0
            elif name == "one":
                hot = k == 0
            elif name in ("split", "split-check", "watch"):
                pulse = 25
                hot = i in (0, 2, 4, 6)
                if name == "watch" and i > 0:
                    hot = hot and red(o) and o.transmission_rgb[1] >= 0.5
        return Action(
            target, self.power if hot else 0.0, pulse, o.height_cm, irrigation=k < 40
        )


def analyse(rows):
    def first(ok):
        return next((r["time_s"] for r in rows if ok(r)), None)

    return dict(
        first_rim_s=[first(lambda r: r["front_mm"][j] > 0) for j in range(2)],
        below_limit_s=first(lambda r: r["latent_bleed_ml_min"] <= bipolar.DRY_LIMIT),
        rise_1s_c=next(
            (r["epidural_rise_c"] for r in rows if r["time_s"] == 1.0), None
        ),
    )


def signature():
    """Identify the actual Python and native solver sources, without recording paths."""
    src = Path(bipolar.__file__).resolve().parents[1]
    h = hashlib.sha256()
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".cpp", ".hpp"):
            h.update(p.relative_to(src).as_posix().encode() + b"\0")
            h.update(p.read_bytes())
    for name in ("bipolar_study.py", "occult_policy.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def digest(obj):
    s = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


def profile():
    from drillbench.engine import wp

    return dict(
        protocol=PROTOCOL,
        task=bipolar.TASK,
        engine=bipolar.ENGINE,
        source=signature(),
        device=wp.get_device().name,
        warp=wp.__version__,
    )


def run(access, c):
    config = Setting(
        gap_mm=c.gap_mm,
        covered=c.covered,
        tip=Electrode(radius_mm=PROBE, share=c.share),
    )
    start = perf_counter()
    e = bipolar.treat(
        access,
        Protocol(c.protocol, watts=c.watts),
        setting=config,
        height_cm=c.height_cm,
        cut=c.cut,
    )
    return dict(
        case=asdict(c),
        summary=e.summary,
        readout=analyse(e.trace),
        trace=e.trace,
        trace_digest=digest(e.trace),
        wall_s=perf_counter() - start,
    )


def audit(c, r):
    if c != Study(**r["case"]) or digest(r["trace"]) != r["trace_digest"]:
        raise ValueError("Changed fixture or trace")
    s = r["summary"]
    z = s["preparation"]
    if (
        s["task"] != bipolar.TASK
        or s["engine"] != bipolar.ENGINE
        or abs(z["time_s"] - 3.5) > 1e-10
        or z["gaps"] != 2 * int(c.cut)
        or r["readout"] != analyse(r["trace"])
    ):
        raise ValueError("Incompatible preparation or readout")
    log = r["trace"]
    if log[0]["time_s"] != 0.0 or abs(log[-1]["time_s"] - s["report_s"]) > 1e-8:
        raise ValueError("Missing decision boundary")
    dec = s["decision"]
    last = s["final"]
    policy = Protocol(c.protocol, watts=c.watts)
    joules = 0.0
    answer = None
    for i, row in enumerate(log):
        if i:
            if not isinstance(answer, Action) or asdict(answer) != row["action"]:
                raise ValueError("Actions must be reproducible from observations")
            duration = row["time_s"] - log[i - 1]["time_s"]
            if (
                not -1e-10 <= duration <= 0.1 + 1e-10
                or abs(duration - 0.1) > 1e-8
                and not (i == len(log) - 1 and s["stop_reason"] == "air_ingress")
            ):
                raise ValueError("Missing or duplicated observation")
            joules += min(duration, answer.pulse_ms / 1000.0) * answer.power_w
        a = row["action"] or {}
        public = bipolar.Observation(
            row["time_s"],
            tuple(row["tip_mm"]),
            row["station"],
            row["height_cm"],
            a.get("irrigation", True),
            a.get("vacuum_mmhg"),
            tuple(row["transmission_rgb"]),
            bipolar.field_view.unpack(row["view"]),
        )
        answer = policy(public)
    if s["stop_reason"] == "finish" and (
        not isinstance(answer, bipolar.Finish) or answer.status != s["finish"]
    ):
        raise ValueError("Unexpected report")
    outcome = bipolar.assess(dec, last, s["stop_reason"])
    marks = bipolar.score(
        s["finish"], log[-1]["latent_bleed_ml_min"], log[-1]["station"] == "lift"
    )
    if any(dec[k] != v for k, v in marks.items()) or any(
        s[k] != v for k, v in outcome.items()
    ):
        raise ValueError("Inconsistent outcome")
    for endpoint, clock in (
        (dec, s["report_s"]),
        (last, s["report_s"] + bipolar.COOLING_S * s["followed"]),
    ):
        water = endpoint["hydraulics"]
        energy = endpoint["energy"]
        if (
            endpoint["exposure"] != (endpoint["nerve_dose"] >= 1.0)
            or abs(endpoint["thermal_s"] - clock) > 1.0e-8
            or abs(water["time_s"] - clock - 3.5) > 1.0e-8
            or abs(energy["tissue_j"] - joules * c.share) > 1e-8
            or abs(energy["saline_j"] - joules * (1 - c.share)) > 1e-8
            or max(
                endpoint["heat_error"],
                *(
                    water[key]
                    for key in (
                        "water_error",
                        "volume_error",
                        "network_balance",
                        "blood_error",
                        "supply_error",
                    )
                ),
            )
            > 1e-6
            or not c.cut
            and (water["blood_ml"] or endpoint["latent_bleed_ml_min"])
        ):
            raise ValueError("Time, flow or power ledger disagrees with the experiment")


def _write(path, value):
    if path.exists():
        raise FileExistsError(path.name)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def study(folder, *, out=None, groups=GROUPS, grids=(3, 6)):
    folder.mkdir(parents=True, exist_ok=True)
    version = profile()
    chosen = [c for c in design() if c.group in groups and c.n in grids]
    if not chosen:
        raise ValueError("Empty selection")
    access = {}
    cases = []
    for i, c in enumerate(chosen, 1):
        name = folder / (c.label + ".json")
        if out is None and not name.exists():
            print(i, len(chosen), "start", c.label, flush=True)
            if 3 not in access:
                access[3] = prepare()
            if c.n == 6 and 6 not in access:
                access[6] = refine(access[3])
            trial = run(access[c.n], c)
            audit(c, trial)
            _write(name, dict(profile=version, trial=trial))
            print(i, "done", c.label, round(trial["wall_s"], 1), flush=True)
        record = json.loads(name.read_text())
        if version != record["profile"]:
            raise ValueError("Results from a different build or device")
        r = record["trial"]
        audit(c, r)
        cases.append({k: v for k, v in r.items() if k != "trace"})
    if out is not None:
        _write(out, dict(profile=version, cases=cases))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--grids", type=int, nargs="+", choices=(3, 6), default=(3, 6))
    a = p.parse_args()
    study(a.work, out=a.out, groups=a.groups, grids=a.grids)


if __name__ == "__main__":
    main()
