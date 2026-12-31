"""Run paired CPU cuts from public paired height fields.

Write one immutable measurement and one local position history per physical
prefix. The controller never gets the archive, CT labels, or registration.
The separate report reads completed records without moving the arm again.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np

from drillbench.studio.wedge import Wedge, Envelope, fit_planes
from .laminar_measure import SPLITS, ROOT as MEASURED
from .wedge_pose import Mount, Offset, Machine, Curved
from .wedge_cut import Trial, Track, compare

ROOT = Path(".build/wedge")
SURFACES = ("008-L4-R", "031-L4-R")
ANGLES = (5, 10, 15, 20, 25)
# Standalone shifts and pitch, plus both signs of pitch at the requested shift.
OFFSETS = tuple(
    (z, pitch)
    for z in (0.0, 0.125, -0.125, 0.25, -0.25, 0.50, -0.50)
    for pitch in (0.0, 1.0, -1.0, 2.0, -2.0)
    if (z == 0.0 and pitch != 0.0)
    or (z != 0.0 and pitch == 0.0)
    or (abs(z) == 0.50 and abs(pitch) == 2.0)
)
MODES = ("flat", "along", "normal")
GROUPS = ("nominal", "angle", "curved", "pitch", "offset")
MECHANICS = (
    "scripts/research/wedge_pose.py",
    "scripts/research/wedge_cut.py",
    "scripts/research/breakthrough_signal.py",
    "drillbench/spine/arm.py",
    "benchmarks/breakthrough-rules.json",
    "benchmarks/fluted-spacing.json",
) + tuple(
    "drillbench/studio/" + p + ".py"
    for p in (
        "actuation",
        "current",
        "sweep",
        "servo",
        "milling",
        "lamina",
        "wedge",
        "laminar_window",
        "struts",
        "fluted",
        "plate",
        "cut",
        "material",
        "fragments",
        "population",
        "contact_law",
    )
)


@lru_cache(maxsize=1)
def stamp():
    digest = sha256()
    for path in MECHANICS:
        digest.update(path.encode())
        digest.update(sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()


def ranks():
    return {
        f"{code}-L4-{side}": 2 * i + j
        for i, code in enumerate(SPLITS["development"] + SPLITS["evaluation"])
        for j, side in enumerate(("L", "R"))
    }


def sites(data):
    if (
        data["format"] != "laminar-window/1"
        or tuple(s["case"] for s in data["scans"]) != SPLITS[data["split"]]
    ):
        raise ValueError("Unexpected split")
    return {
        row["site"]: row
        for s in data["scans"]
        for row in s["windows"]
        if row["status"] == "measured" and "-L4-" in row["site"] and "patch" in row
    }


def windows(split):
    src = Path("benchmarks") / f"laminar-{split}.json"
    return json.loads(
        (src if src.exists() else MEASURED / (split + ".json")).read_text()
    )


@dataclass(frozen=True)
class Job:
    group: str
    site: str
    mode: str
    sample: Wedge
    kind: str = "wedge"
    offset: Offset = Offset()
    inverse_pitch: int = 3

    @property
    def key(self):
        z = round(self.offset.shift_mm * 1000)
        pitch = round(self.offset.pitch_deg)
        return f"{self.group}-{self.site}-{self.kind}-{self.mode}-{z:+04d}-{pitch:+d}-h{self.inverse_pitch}"

    @property
    def seed(self):
        return 8100 + self.sample.net


def jobs(data):
    design = []
    for site, row in sites(data).items():
        net = ranks()[site]
        f = fit_planes(Envelope.unpack(row["patch"]), net=net)
        sample = f.wedge
        plate = Wedge(thickness=sample.thickness, net=net)
        design.append(Job("nominal", site, "flat", plate, "plate"))
        for mode in MODES:
            design.append(Job("nominal", site, mode, sample))
            for shift, pitch in OFFSETS:
                design.append(
                    Job("offset", site, mode, sample, offset=Offset(shift, pitch))
                )
            if site in SURFACES:
                design.append(Job("curved", site, mode, sample, "curved"))
                design.append(Job("pitch", site, mode, sample, inverse_pitch=6))
    if data["split"] == "development":
        # Same material, depth and noise while changing one slope at a time.
        def angle(label, **kwargs):
            sample = Wedge(thickness=9.34, net=24, **kwargs)
            for mode in MODES:
                design.append(Job("angle", label, mode, sample, "synthetic"))
                if label in {"zero", "inner_x15", "inner_y10", "inner_y15"}:
                    design.append(
                        Job("pitch", label, mode, sample, "synthetic", inverse_pitch=6)
                    )

        angle("zero")
        for name in ["outer_x", "outer_y", "inner_x", "inner_y"]:
            for d in ANGLES:
                angle(name + str(d), **{name + "_deg": d})
    return sorted(design, key=lambda j: (GROUPS.index(j.group), j.key))


def paths(root, job):
    return root / (job.key + ".json"), root / (job.key + ".npz")


def fingerprint(array):
    return sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def curve_path(root, job):
    return (
        root
        / "access"
        / (job.site + ("-normal" if job.mode == "normal" else "-fixed") + ".npz")
    )


def simulate(root, job):
    path, raw = paths(root, job)
    cfg = dict(job=asdict(job), seed=job.seed, physics=stamp())
    curve = None
    if job.kind == "curved":
        with np.load(curve_path(root, job), allow_pickle=False) as f:
            cfg["surface"] = fingerprint(np.stack([f["top"], f["base"]]))
            curve = Curved(f["top"], f["base"], float(f["pitch"]))
    if path.exists():
        old = json.loads(path.read_text())
        if not raw.exists() or old["input"] != cfg:
            raise ValueError("Conflicting cached run " + job.key)
        return False
    mount = Mount(job.sample, normal=job.mode == "normal", error=job.offset)
    world = Machine(mount, curve=curve, h=1 / job.inverse_pitch)
    trial = Trial(world, job.seed)
    traces = {}
    results = compare(trial, Track(job.sample, job.mode), trace=traces.__setitem__)
    if set(traces) != set(results):
        raise AssertionError("Missing mechanical branch")
    for name, v in results.items():
        v["trace"] = fingerprint(traces[name])
    row = dict(input=cfg, angle_deg=mount.turn_deg, results=results)
    with raw.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, **traces)
    raw.with_suffix(".tmp").replace(raw)
    path.with_suffix(".tmp").write_text(
        json.dumps(row, allow_nan=False, sort_keys=True) + "\n"
    )
    path.with_suffix(".tmp").replace(path)
    return True


def run(data, root, groups, workers):
    if not 1 <= workers <= 5:
        raise ValueError("Use one to five CPU workers")
    root.mkdir(parents=True, exist_ok=True)
    tasks = [j for j in jobs(data) if j.group in groups]
    if len({j.key for j in tasks}) != len(tasks) or not tasks:
        raise ValueError("No unique work list")
    start = monotonic()
    print("queued", len(tasks), stamp(), flush=True)
    failed = []
    with ProcessPoolExecutor(workers) as pool:
        batch = {pool.submit(simulate, root, j): j.key for j in tasks}
        for i, done in enumerate(as_completed(batch), 1):
            try:
                result = "ok" if done.result() else "reuse"
            except Exception as exc:
                failed.append((batch[done], exc))
                result = repr(exc)
            print(
                i,
                len(tasks),
                round(monotonic() - start, 1),
                batch[done],
                result,
                flush=True,
            )
    if failed:
        raise RuntimeError(failed)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SPLITS, default="development")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=["nominal"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    run(windows(args.split), args.root, args.groups, args.workers)


if __name__ == "__main__":
    main()
