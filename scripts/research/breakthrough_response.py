"""Try a physical 2 mm withdrawal at the end of the first alarming packet.

Both observers branch from the unaltered breathing trace. No policy reads a
referee array. The full trace is retained to count recurring premature alerts,
but a policy does not get a second try after a premature withdrawal.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from drillbench.studio.branch import Moment
from .breath_study import tail
from .breakthrough_fit import RULES
from .breakthrough_meter import PRIMARY_SD, measure, seeds
from .breakthrough_score import THIN_MM, us
from .breakthrough_signal import PACKET, available, channels, corrected, events
from .breakthrough_trace import (
    DEVELOP,
    EVALUATE,
    Recording,
    capture,
    label,
    read,
    references,
    selected,
    velocity,
)
from .laminotomy_policy import ALONG

NAMES = ("arm", "marker")


def remaining(world):
    """Same partially worn columns as Sweep's first-hole test. Exclude outside air."""
    g = world.grid
    residual = np.sum(g.solid * (1 - g.wear), axis=2) * g.h
    return float(residual[world.columns].min())


class ThinWall(Recording):
    """Keep one referee timestamp because remaining stock can only decrease."""

    def __init__(self, job):
        super().__init__(job)
        self.thin_s = None

    def _referee(self, r):
        super()._referee(r)
        cut = r.tick.sample.cut
        if (
            self.thin_s is None
            and cut.removed_mm3
            and remaining(self.machine.world) < THIN_MM
        ):
            self.thin_s = cut.time_s


def triggers(arm, marker_mm, procedures):
    """First crossing, whether the plate is intact or not. No truth input."""
    if len(arm) % PACKET:
        raise ValueError("Wait for the complete packet")
    scores = channels(arm, ALONG)
    out = {}
    for marker, (name, p) in enumerate(zip(NAMES, procedures, strict=True)):
        if bool(marker) != p["marker"]:
            raise ValueError("Unknown marker setting")
        if p["selected"] is None:
            continue
        rule = p["settings"][p["selected"]]
        speed = velocity(marker_mm, len(arm)) if marker else None
        alarms = events(corrected(scores[rule["signal"]], speed), rule["threshold"])
        if len(alarms):
            out[name] = int(alarms[0])
    return out


def lift(run, *, seconds=None):
    """Withdraw as in breath.json and recover the untouched reference state."""
    system = run.system
    keep = Moment(system)
    if seconds is None:
        seconds = system.breath.period_s
    try:
        post = tail(system, run._case.thickness_mm, True, seconds)
        w = system.world
        g = w.grid
        residual = np.sum(g.solid * (1 - g.wear), axis=2) * g.h
        return dict(
            opened_s=w.through["time_s"] if w.through else None,
            pre_mm2=run.opened_mm2,
            post_mm2=float(np.count_nonzero(w.columns & (residual < 1.0e-8)) * g.h**2),
            pre_peak_mm=run.peak_depth,
            peak_mm=post["peak_mm"],
            raised_mm=post["raised_mm"],
            first_dura_s=post["first_dura_s"],
            peak_n=post["peak_n"],
        )
    finally:
        keep.back()


class Forks:
    def __init__(self, procedures, *, power_seed=None):
        self.power_seed = power_seed
        self.procedures = procedures
        self.results = {}

    def detect(self, packet):
        # Tests can supply packets already in sensor space. Physical trials
        # always supply a seed and archive the unchanged spindle trace.
        arm = packet["arm"]
        if self.power_seed is not None:
            arm = measure(arm, self.power_seed)
        return triggers(arm, packet["marker_mm"], self.procedures)

    def observe(self, run):
        if len(self.results) == len(NAMES):
            return
        packet = run.capture()
        first = self.detect(packet)
        fork = None
        for name, index in first.items():
            if name in self.results:
                continue
            if index // PACKET + 1 != len(run.blocks):
                raise ValueError("Cannot withdraw retrospectively")
            if fork is None:
                fork = lift(run)
            self.results[name] = dict(sample=index, action_s=available(index), **fork)

    def check(self, record):
        expected = self.detect(record)
        actual = {k: r["sample"] for k, r in self.results.items()}
        if actual != expected or any(
            r["action_s"] != available(r["sample"]) for r in self.results.values()
        ):
            raise ValueError("Online alarm differs from the sensor archive")


def validate_geometry(meta):
    first, thin = meta["first_s"], meta["thin_s"]
    if (first is None) != (meta["first_depth_mm"] is None):
        raise ValueError("Unknown depth at the first opening")
    if first is not None and (thin is None or us(first) < us(thin)):
        raise ValueError("Hole before the floor became thin")


def verified(meta, record, procedures, digest, *, job=None):
    if meta.get("rules_sha256") != digest:
        raise ValueError("Stale intervention under a different detector")
    seed = meta.get("power_seed")
    if job is not None and seed != seeds()[job]:
        raise ValueError("Shaft noise from a different trial")
    forks = Forks(procedures, power_seed=seed)
    forks.results = meta["branches"]
    forks.check(record)


def rules():
    raw = RULES.read_bytes()
    spec = json.loads(raw)
    if (
        spec["format"] != "first-opening/2"
        or spec["shaft_sd_w"] != PRIMARY_SD
        or tuple(spec["develop"]) != DEVELOP
        or tuple(spec["evaluate"]) != EVALUATE
        or spec["chosen"] not in (0, 1)
    ):
        raise ValueError("Invalid first-opening split")
    return spec, sha256(raw).hexdigest()


def run_one(job, reference, path, procedures, digest):
    if job.case not in EVALUATE:
        raise ValueError("The response experiment holds out both thickness extremes")
    power_seed = seeds()[job]
    forks = Forks(procedures, power_seed=power_seed)

    def close(run, record):
        forks.check(record)
        return dict(
            branches=forks.results,
            rules_sha256=digest,
            power_seed=power_seed,
            first_depth_mm=run.tail[0][1] if run.tail else None,
            thin_s=run.thin_s,
        )

    status = capture(
        job, reference, path, recorder=ThinWall, observe=forks.observe, extra=close
    )
    meta, record = read(path, job, reference)
    validate_geometry(meta)
    verified(meta, record, procedures, digest, job=job)
    return status


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = p.parse_args()
    folder = args.folder / "evaluate"
    spec, digest = rules()
    folder.mkdir(parents=True, exist_ok=True)
    refs = references()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(
                run_one,
                j,
                refs[j],
                folder / (label(j) + ".npz"),
                spec["procedures"],
                digest,
            ): j
            for j in selected("evaluate")
        }
        for i, f in enumerate(as_completed(futures), 1):
            print(i, len(futures), label(futures[f]), f.result(), flush=True)


if __name__ == "__main__":
    main()
