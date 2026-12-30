"""Replay matched L4 experiments, also auditing states between motion requests."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import map_coordinates

from ..atlas.env import Lab
from ..navigation import CASES, DEVELOPMENT
from ..navigation.fixtures import bone
from ..spine.anatomy import LO, HI, STEP
from .bench import OUTPUT, write
from .core import asset_id, FORMAT, score, evidence
from .coupled import Coupled, ENGINE, TASK, PROGRAMS, requests

ROOT = OUTPUT / "contact"


def node_counts(w):
    """Independently resample the moving stock and fixed bones at material nodes."""
    t = w.tissue
    pos = t.rest + t.u
    dynamic = ((pos >= LO) & (pos <= HI)).all(axis=1)
    points = (pos + w.bone.center).T
    density = map_coordinates(w.bone.src, points, order=1)
    density[dynamic] = map_coordinates(
        w.stock.field, ((pos[dynamic] - LO) / STEP).T, order=1, mode="nearest"
    )
    hits = (density >= 0.5) | (map_coordinates(t.p.neighbor, points, order=1) >= 0.5)
    return int(hits[t.p.fixed].sum()), int(hits[~t.p.fixed].sum())


class Audited(Coupled):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_samples = 0
        self.probe_hits = 0
        self.previous_tip = None
        self.max_travel = 0.0

    def _tissue_step(self, tip, r, move):
        super()._tissue_step(tip, r, move)
        if self.tool == "probe":
            self.probe_samples += 1
            self.probe_hits += int(self.collision(tip, self.tool))
            if self.previous_tip is not None:
                self.max_travel = max(
                    self.max_travel, float(np.linalg.norm(tip - self.previous_tip))
                )
            self.previous_tip = tip.copy()


def trial(lab, code, policy, lag):
    w = Audited(lab, code, False)
    rows = [dict(request="reset", **w.record())]
    anchors, free = node_counts(w)
    exchange_force = exchange_cut = mass_error = 0.0
    previous = None
    for action in requests(w, policy):
        previous = rows[-1]
        row = w.step(action, lag=lag, render=False)
        rows.append(row)
        a, b = node_counts(w)
        anchors, free = max(a, anchors), max(b, free)
        if row["tool"] != previous["tool"]:
            exchange_force = abs(row["force"] - previous["force"])
            exchange_cut = abs(row["cut"] - previous["cut"])
        mass_error = max(
            mass_error,
            abs(row["cut"] - row["dust"] - row["dust_out"]),
            abs(row["issued"] - row["active"] - row["drained"]),
        )
    metrics = score(rows)
    digest = evidence(rows)
    project = dict(
        format=FORMAT,
        engine=ENGINE,
        task=TASK,
        case=code,
        asset=asset_id(code),
        policy=policy,
        lag=lag,
        paths=[dict(digest=digest)],
    )
    name = f"{code}-{policy}-{lag * 100}.json"
    tick = max(
        (r["step"] for r in rows if r["tool"] == "probe" and r["command"] == "lower"),
        default=0,
    )
    write(
        ROOT / "projects" / name, dict(project=project, tick=tick, index=0, compare=0)
    )
    return dict(
        case=code,
        split="development" if code in DEVELOPMENT else "evaluation",
        policy=policy,
        lag_ms=lag * 100,
        project=name,
        digest=digest,
        **metrics,
        anchors_inside=anchors,
        free_inside=free,
        probe_substeps=w.probe_samples,
        probe_hits=w.probe_hits,
        max_probe_step=w.max_travel,
        exchange_force_delta=exchange_force,
        exchange_cut_delta=exchange_cut,
        mass_error=mass_error,
        anchor_count=int(w.tissue.p.fixed.sum()),
        tissue_nodes=len(w.tissue.ids),
    )


def run_case(code):
    lab = Lab(loader=bone)
    return [trial(lab, code, p, lag) for p in PROGRAMS for lag in (0, 1)]


def main():
    (ROOT / "projects").mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for batch in pool.map(run_case, CASES):
            rows.extend(batch)
            print(
                batch[0]["case"],
                [(r["probe_contact"], r["probe_hits"], r["blocked"]) for r in batch],
                flush=True,
            )
    with (ROOT / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    groups = []
    for split in ("development", "evaluation"):
        for policy in PROGRAMS:
            select = [r for r in rows if r["policy"] == policy and r["split"] == split]
            groups.append(
                dict(
                    split=split,
                    policy=policy,
                    n=len(select),
                    probe_contact=sum(r["probe_contact"] for r in select),
                    drill_contact=sum(r["peak_drill_load"] > 1e-6 for r in select),
                    blocked=sum(r["blocked"] > 0 for r in select),
                    protected=sum(r["peak_protected"] > 0 for r in select),
                    previous_depth_exceeded=sum(r["spill"] > 0 for r in select),
                )
            )
    summary = dict(
        engine=ENGINE,
        task=TASK,
        episodes=len(rows),
        groups=groups,
        checked_states=len(rows) * 106,
        probe_steps=sum(r["probe_substeps"] for r in rows),
        probe_hits=sum(r["probe_hits"] for r in rows),
        maxima={
            k: max(r[k] for r in rows)
            for k in (
                "anchors_inside",
                "free_inside",
                "max_probe_step",
                "exchange_force_delta",
                "exchange_cut_delta",
                "mass_error",
                "peak_nerve",
                "peak_probe_load",
                "max_force_step",
            )
        },
    )
    write(ROOT / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if any(
        r["anchors_inside"]
        or r["free_inside"]
        or r["probe_hits"]
        or r["swaps"] != 1
        or r["exchange_cut_delta"]
        or r["mass_error"] > 1e-8
        or (r["policy"] != "contact" and r["probe_contact"])
        for r in rows
    ):
        raise RuntimeError("Inspect failed coupled checks in episodes.csv")


if __name__ == "__main__":
    main()
