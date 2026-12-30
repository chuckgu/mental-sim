"""Read each trajectory twice. The extra optical pass never drives the tube."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from drillbench.scope.optics import CAM
from drillbench.studio.lamina import Experiment, TOP
from drillbench.studio.lavage import Lavage, controller, _measurement
from drillbench.studio.turbidity import clarity
from drillbench.studio.visibility import Aperture, OPTICS, ROOF_MM
from drillbench.studio.wet import irrigate


def interval_to_face():
    eye = CAM.origin - TOP
    f = CAM.axes[2]
    enter = (8.0 - eye[2]) / f[2]
    exit_at = -eye[2] / f[2]
    return dict(
        camera_z_mm=float(eye[2]),
        to_top_mm=float(exit_at),
        counted_mm=float(exit_at - enter),
    )


def one(width):
    t = irrigate(Experiment(width=width), capture=False)
    sim = Lavage(t)
    b = sim.bath
    p = b.cloud
    choose = controller("inside")
    old = Aperture(
        p, roof_mm=0.0, prefix=b.source.end(b.seconds[t.wash_tick]), seed=sim.half_seed
    )
    bone = t.trial.world.case.lamina
    depth = bone.thickness - bone.shell
    samples = []
    while True:
        row = _measurement(sim, b.state())
        tau = old.observe()
        f, h = None, None
        if row["floor_visible"] is not None:
            f = old.floor_detail(tau, depth).visible
            h = old.floor_detail(tau, depth, half=True).visible
        samples.append(
            dict(
                time_s=row["time_s"],
                before=clarity(tau),
                after=row["transmission"],
                half_before=clarity(old.half_tau),
                half_after=row["half_transmission"],
                roof_mm3=row["roof_mm3"],
                roof_mineral_mm3=row["roof_mineral_mm3"],
                roof_marrow_mm3=row["roof_marrow_mm3"],
                before_floor=f,
                after_floor=row["floor_visible"],
                half_before_floor=h,
                half_after_floor=row["half_floor_visible"],
            )
        )
        if sim.done:
            break
        sim.step(choose(sim.observe()))
    report = b.report()
    if sim.motion.failed or sim.motion.tool.contacts:
        raise RuntimeError("Unexpected tool path")
    if any(
        x["after"] < x["before"] - 1.0e-6
        or (
            x["after_floor"] is not None
            and x["after_floor"] < x["before_floor"] - 1.0e-6
        )
        for x in samples
    ):
        raise RuntimeError("Hiding suspended packets increased extinction")
    peak = max(
        (r for r in samples if r["before_floor"] is not None),
        key=lambda r: r["after_floor"] - r["before_floor"],
    )
    return dict(
        path="sweep" if width else "narrow",
        engine=report["engine"],
        task=t.task,
        packets=p.end,
        max_extinction_mm2=b.resolution.max_extinction_mm2,
        peak_delta_pp=100 * (peak["after_floor"] - peak["before_floor"]),
        peak_s=peak["time_s"],
        peak_roof_mm3=max(r["roof_mm3"] for r in samples),
        mean_delta_pp=100
        * float(
            np.trapezoid(
                [r["after"] - r["before"] for r in samples],
                [r["time_s"] for r in samples],
            )
        )
        / b.time_s,
        max_final_area_error=max(
            m.area_error(half=h) for m in (sim.meter, old) for h in (False, True)
        ),
        samples=samples,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists")
    record = dict(optics=OPTICS, exclusion_mm=ROOF_MM, ray=interval_to_face(), runs=[])
    for w in (0.0, 3.0):
        row = one(w)
        record["runs"].append(row)
        print(row["path"], row["peak_delta_pp"], row["samples"][-1], flush=True)
    with args.out.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
