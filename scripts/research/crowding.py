"""Weigh local exposure by residence and distinguish new discharge from trapped material."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from drillbench.engine import wp
from drillbench.studio.cloud import MINERAL, ASPIRATED, SUSPENDED
from drillbench.studio.lavage import Lavage, Resolution, policy
from drillbench.studio.wet import Experiment, record

LEVELS = (0.001, 0.10, 0.30, 0.40, 0.55)


class Residence:
    def __init__(self):
        self.samples = 0
        self.weights = {}

    def add(self, b):
        self.samples += 1
        st = b.state()
        ids = np.flatnonzero(st.status < ASPIRATED)
        phases = b.source.phase[ids]
        v = b.source.volume_mm3[ids]
        h = b.fluid.box.pitch
        cell = np.floor((st.position_mm[ids] - b.fluid.box.lower) / h).astype(int)
        _, ix = np.unique(
            np.ravel_multi_index(cell.T, np.array(b.fluid.box.shape) - 2),
            return_inverse=True,
        )
        solid = phases == MINERAL
        moving = solid & (st.status[ids] == SUSPENDED)
        all_phases = np.ones_like(solid)
        for name, select, weight in [
            ("mineral", solid, solid),
            ("suspended_mineral", moving, moving),
            ("combined", all_phases, all_phases),
            ("mineral_in_combined", solid, all_phases),
        ]:
            phi = np.bincount(ix, weights=v * weight)[ix[select]] / h**3
            vol = v[select]
            w = self.weights.setdefault(name, np.zeros(len(LEVELS) + 1))
            w[0] += vol.sum()
            for i, level in enumerate(LEVELS):
                w[1 + i] += vol[phi >= level].sum()

    def report(self):
        return dict(
            samples=self.samples,
            **{
                name: dict(
                    volume_time_mm3_s=float(w[0] * 0.1),
                    share_above=(w[1:] / w[0]).tolist() if w[0] else None,
                )
                for name, w in self.weights.items()
            },
        )


def issued(src, box, limit):
    # Same outlet and mechanical tick. No advection, capture or older particles.
    ijk = np.floor((src.position_mm - box.lower) / box.pitch).astype(int)
    where = np.ravel_multi_index(ijk.T, np.array(box.shape) - 2)
    tick = np.rint(src.time_s * 1e6).astype(np.int64)
    _, group = np.unique(where + tick * int(np.prod(box.shape)), return_inverse=True)
    phi = np.bincount(group, weights=src.volume_mm3) / box.pitch**3
    return dict(
        max_fraction=float(phi.max(initial=0)),
        overload_share=float(phi[phi > limit].sum() / phi.sum()),
        excess_share=float(np.maximum(phi - limit, 0).sum() / phi.sum()),
    )


def measure(tape, name, resolution):
    start = perf_counter()
    sim = Lavage(tape, resolution=resolution)
    b = sim.bath
    x = Residence()
    short = None
    obs = sim.observe()
    history = []
    source = b.source
    digest = sha256()
    for field in (
        source.time_s,
        source.volume_mm3,
        source.diameter_mm,
        source.phase,
        source.velocity_mm_s,
        source.density,
    ):
        digest.update(np.ascontiguousarray(field))
    while not sim.done:
        obs = sim.step(policy(name, obs))
        history.append((obs.time_s, obs.transmission, obs.rpm))
        x.add(b)
        if b.elapsed_us == 7_000_000:
            short = x.report()
    r = b.report()
    v = r["mineral_mm3"]
    total = v["released"] + r["marrow_mm3"]["released"]
    hits = b.packing.history()
    if abs(hits["total_mm3"] - r["packing"]["displaced_mm3"]) > 1e-5 * total:
        raise RuntimeError("Per-packet counters disagree with integer ledger")
    t, T, rpm = np.array(history).T
    return dict(
        engine=r["engine"],
        task=r["task"],
        policy=name,
        pitch_mm=resolution.pitch,
        path="sweep" if tape.trial.world.case.width else "narrow",
        settings=r["resolution"],
        source=digest.hexdigest(),
        outlets=sha256(np.ascontiguousarray(source.position_mm)).hexdigest(),
        issued=issued(source, b.fluid.box, resolution.fill),
        cutting_T=float(np.median(np.r_[1.0, T[rpm > 0]])),
        mean_T=float(np.trapezoid(np.r_[1.0, T], np.r_[0.0, t]) / t[-1]),
        floor_mm3=r["mineral_on_floor_mm3"],
        tool_mm3=r["mineral_on_tool_mm3"],
        mineral_mm3=v,
        marrow_mm3=r["marrow_mm3"],
        aspirated=v["aspirated"] / v["released"],
        wall_s=perf_counter() - start,
        emitted_mm3=total,
        packing=r["packing"],
        counts=hits,
        corrections_per_release=hits["total_mm3"] / total,
        corrections_first_ms=hits["first_ms_mm3"] / total,
        corrections_overload=hits["young_overload_mm3"] / total,
        flow_error=r["max_flow_relative"],
        material_error=r["max_material_relative"],
        full=x.report(),
        first_seven_s=short,
    )


def report(**physics):
    wp.init()
    raw = []
    for width, name in ((0.0, "beside"), (3.0, "none")):
        tape = record(Experiment(width=width), capture=False)
        for n in (3, 6):
            r = measure(tape, name, Resolution(1 / n, **physics))
            print(
                r["path"],
                n,
                "floor",
                round(r["floor_mm3"], 4),
                "corrections",
                round(r["corrections_per_release"], 3),
                round(r["corrections_first_ms"], 3),
                round(r["corrections_overload"], 3),
                r["counts"],
                "elapsed",
                round(r["wall_s"], 2),
                flush=True,
            )
            print(r["full"], flush=True)
            raw.append(r)
    return dict(
        device=wp.get_device().name,
        warp=wp.__version__,
        levels=LEVELS,
        measurements=raw,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hindered", type=float, default=0.0)
    p.add_argument("--reflected", action="store_true")
    p.add_argument("--outlet", type=float, default=0.0)
    args = p.parse_args()
    out = args.out
    if out.exists():
        p.error("Output already exists")
    rows = report(
        hindered_n=args.hindered, reflected=args.reflected, outlet_mm=args.outlet
    )
    with out.open("x") as f:
        json.dump(rows, f, allow_nan=False, indent=2)
        f.write("\n")
