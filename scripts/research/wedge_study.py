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
# Preserve the signed height errors and both pitch signs at 0.5 mm.
OFFSETS = tuple(
    (z, pitch)
    for z in (0.25, -0.25, 0.50, -0.50)
    for pitch in ((0.0,) if abs(z) == 0.25 else (0.0, 2.0, -2.0))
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
    # The dry collision checks read only the shaft radius from the fluid model.
    from drillbench.studio.current import SHAFT

    digest = sha256()
    digest.update(b"drillbench.studio.current.SHAFT\0")
    digest.update(float(SHAFT).hex().encode("ascii"))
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


def modes(split):
    if split not in SPLITS:
        raise ValueError("Unknown specimen set")
    return MODES if split == "development" else ("flat", "along")


def jobs(data):
    design = []
    for site, row in sites(data).items():
        net = ranks()[site]
        f = fit_planes(Envelope.unpack(row["patch"]), net=net)
        sample = f.wedge
        plate = Wedge(thickness=sample.thickness, net=net)
        design.append(Job("nominal", site, "flat", plate, "plate"))
        for mode in modes(data["split"]):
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


def correction(job):
    return (
        job.kind == "wedge"
        and job.mode == "along"
        and job.group in {"nominal", "offset"}
    )


def targets(job):
    if not correction(job):
        return set()
    result = {"anchor", "inspect02", "inspect10"}
    if (
        job.site[:3] in SPLITS["development"]
        and job.offset.pitch_deg == 0
        and abs(job.offset.shift_mm) in (0.0, 0.50)
    ):
        result.update({"anchor55", "inspect02_55", "inspect10_55"})
    return result


@lru_cache(maxsize=1)
def controller_stamp():
    return sha256(Path(__file__).with_name("wedge_anchor.py").read_bytes()).hexdigest()


def extended_input(cfg, job):
    return {
        **cfg,
        "controller": controller_stamp(),
        "reference": "anchor55" in targets(job),
    }


# The first 42 development pairs recorded both last layers. Only the labels
# changed when 0.45 mm became the primary method. Never relabel a single run.
PAIRED_STAMP = "a62ea72c623ee06a616d4aba1907320da0b9efad09f8046aa30a8a785557c38f"

FIXED_STAMP = "d3354389b3a3a95133c014c9a1822dd44126f64e706105d647679d73f0304465"


def height_names(row, job, expected):
    names = targets(job)
    if row["input"] == expected and set(row["results"]) == names:
        return {k: k for k in names}
    if (
        "anchor55" in names
        and expected["reference"]
        and expected["controller"] == FIXED_STAMP
        and row["input"] == dict(expected, controller=PAIRED_STAMP)
    ):
        both = {"anchor45": "anchor", "anchor": "anchor55"}
        for k in ("inspect02", "inspect10"):
            both[k + "_45"] = k
            both[k] = k + "_55"
        if set(row["results"]) == set(both) and set(both.values()) == names:
            return both
    raise ValueError("Incompatible height record " + job.key)


def _paired(root, job, cfg, parent):
    path, raw = paths(root / "height", job)
    if not path.exists():
        return False
    row = json.loads(path.read_text())
    height_names(row, job, extended_input(cfg, job))
    if not raw.exists() or row["parent"] != parent["results"]["along"]["trace"]:
        raise ValueError("Different parent trajectory " + job.key)
    return True


def _read(root, job, cfg):
    path, raw = paths(root, job)
    if not path.exists():
        return None
    old = json.loads(path.read_text())
    if not raw.exists() or old["input"] != cfg:
        raise ValueError("Conflicting cached run " + job.key)
    return old


def _write(root, job, row, traces):
    path, raw = paths(root, job)
    root.mkdir(exist_ok=True, parents=True)
    if set(traces) != set(row["results"]):
        raise ValueError("Incomplete traces")
    with raw.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, **traces)
    raw.with_suffix(".tmp").replace(raw)
    path.with_suffix(".tmp").write_text(
        json.dumps(row, allow_nan=False, sort_keys=True) + "\n"
    )
    path.with_suffix(".tmp").replace(path)


def simulate(root, job):
    cfg = dict(job=asdict(job), seed=job.seed, physics=stamp())
    curve = None
    if job.kind == "curved":
        with np.load(curve_path(root, job), allow_pickle=False) as f:
            cfg["surface"] = fingerprint(np.stack([f["top"], f["base"]]))
            curve = Curved(f["top"], f["base"], float(f["pitch"]))
    old = _read(root, job, cfg)
    extras = targets(job)
    if old is not None and (not extras or _paired(root, job, cfg, old)):
        return False
    mount = Mount(job.sample, normal=job.mode == "normal", error=job.offset)
    world = Machine(mount, curve=curve, h=1 / job.inverse_pitch)
    trial = Trial(world, job.seed)
    traces = {}
    track = Track(job.sample, job.mode)
    if extras:
        from .wedge_anchor import compare_heights

        results = compare_heights(
            trial, track, reference="anchor55" in extras, trace=traces.__setitem__
        )
        if set(results) != extras | {"along"}:
            raise ValueError("Missing height control")
    else:
        results = compare(trial, track, trace=traces.__setitem__)
    if set(traces) != set(results):
        raise AssertionError("Missing mechanical branch")
    for name, v in results.items():
        v["trace"] = fingerprint(traces[name])

    # Preserve the original independent record and check every state sample
    # via its digest before saving any new forks from that history.
    other = {name: results.pop(name) for name in sorted(extras)}
    motions = {name: traces.pop(name) for name in sorted(extras)}
    row = dict(input=cfg, angle_deg=mount.turn_deg, results=results)
    if old is not None:
        if old != row:
            raise ValueError("Height branch changed the common history " + job.key)
    else:
        _write(root, job, row, traces)
    if extras:
        extra = dict(
            input=extended_input(cfg, job),
            angle_deg=mount.turn_deg,
            parent=results["along"]["trace"],
            results=other,
        )
        _write(root / "height", job, extra, motions)
    return True


def run(data, root, groups, workers):
    schedule(root, workers, [j for j in jobs(data) if j.group in groups], simulate)


def schedule(root, workers, tasks, solver):
    if not 1 <= workers <= 5:
        raise ValueError("Use one to five CPU workers")
    root.mkdir(parents=True, exist_ok=True)
    if len({j.key for j in tasks}) != len(tasks) or not tasks:
        raise ValueError("No unique work list")
    start = monotonic()
    print("queued", len(tasks), stamp(), flush=True)
    failed = []
    with ProcessPoolExecutor(workers) as pool:
        batch = {pool.submit(solver, root, j): j.key for j in tasks}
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
