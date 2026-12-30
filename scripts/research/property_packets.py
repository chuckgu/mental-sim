"""Separate packet-volume resolution from fluid resolution in the /1 control.

This is the legacy property experiment at phase zero, not the /3 policy table.
The split precedes discharge. The carrier mesh and diameter never change.
"""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from drillbench.studio.lavage import evaluate, policy
from drillbench.studio.cloud import release
from drillbench.studio.bath import Resolution
from drillbench.studio.capacity import subdivide
from drillbench.studio.outlet import outlets, discharge
from drillbench.studio.wet import record, Experiment, MIXED, TASK

FIELDS = (
    "time_s",
    "volume_mm3",
    "position_mm",
    "diameter_mm",
    "phase",
    "velocity_mm_s",
    "density",
)


def digest(source):
    check = sha256()
    for key in FIELDS:
        check.update(getattr(source, key).tobytes())
    return check.hexdigest()


def prepare(tape, split):
    if split not in (1, 8):
        raise ValueError("Expected a volume divisor of one or eight")
    # Limit = 0.5 * min(h, 1/9)^3. Halving h here affects only
    # quadrature, not the carrier. Every split precedes the outlet map.
    h = 1 / 9 if split == 1 else 1 / 18
    raw = release(tape.trial)
    src = subdivide(raw, h)
    # Check equivalence to replacing the bound only inside Bath.
    base = subdivide(outlets(tape, raw), h)
    match = outlets(tape, src)
    if digest(match) != digest(base):
        raise RuntimeError("Changed source mapping")
    sectors = np.searchsorted(tape.trial.samples["time_s"], raw.time_s)
    divided = np.searchsorted(tape.trial.samples["time_s"], src.time_s)
    for k in (0, 1):

        def ledger(s, t):
            return np.bincount(t, weights=s.volume_mm3 * (s.phase == k))

        np.testing.assert_allclose(
            ledger(src, divided), ledger(raw, sectors), rtol=1e-12, atol=1e-14
        )
    return src, digest(discharge(tape, base, 0.65))


def sample(tape, n, split, src, expected):
    opt = Resolution(
        pitch=1 / n, reflected=True, feedback=True, hindered_n=4.48, outlet_mm=0.65
    )
    r = evaluate(tape, lambda o: policy("beside", o), resolution=opt, source=src)
    s = r.summary
    if s["task"] != TASK or s["engine"] != MIXED or digest(r.source) != expected:
        raise RuntimeError("Changed transport input")
    m = s["mineral_mm3"]
    return dict(
        task=s["task"],
        engine=s["engine"],
        n=n,
        phase=0,
        volume_divisor=split,
        release=expected,
        packets=s["packets"],
        corrections=s["packing"]["displaced_mm3"]
        / (m["released"] + s["marrow_mm3"]["released"]),
        aspirated=m["aspirated"] / m["released"],
        floor_mm3=s["mineral_on_floor_mm3"],
        max_flow_relative=s["max_flow_relative"],
        max_material_relative=s["max_material_relative"],
    )


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--original", type=Path, default=Path("benchmarks/properties.json"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Output exists")
    baseline = {
        r["n"]: r
        for r in json.loads(args.original.read_text())["trials"]
        if r["path"] == "narrow"
        and r["choice"] == "beside"
        and r["phase"] == 0
        and r["on"]
    }
    t = record(Experiment(width=0.0), capture=False)
    inputs = {split: prepare(t, split) for split in (1, 8)}
    runs = []
    for n in (3, 6):
        for split in (1, 8):
            r = sample(t, n, split, *inputs[split])
            if split == 1 and any(
                r[k] != baseline[n][k]
                for k in ("release", "corrections", "floor_mm3", "aspirated")
            ):
                raise RuntimeError("Could not reproduce archived baseline")
            print(n, split, r, flush=True)
            runs.append(r)
    with args.out.open("x") as f:
        json.dump(
            dict(path="narrow", choice="beside", trials=runs),
            f,
            allow_nan=False,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
