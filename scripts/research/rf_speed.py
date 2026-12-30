"""Compare the two voltage solvers at fixed material maps and in a short pulse.

Wall times exclude native compilation. They are diagnostics on this host.
The perfused sequence is a small, pre-cut numerical fixture.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from drillbench.studio.current import Chamber
from drillbench.studio.ligament import SITE_Z, Contact
from drillbench.studio.probe_path import TARGETS
from drillbench.studio.rf_domain import Tip, layout
from drillbench.studio.rf_drive import Drive
from drillbench.studio.rf_exchange import Electrical
from drillbench.studio.rf_fast import Native, library
from drillbench.studio.rf_field import Conductor
from drillbench.studio.rf_media import Tissue as T, conductivity_map
from drillbench.studio.rf_window import RFWindow
from drillbench.studio.window import Access


def geometry(n, mode, closure, offset=0.02):
    axes = tuple(np.arange(-3 * n, 3 * n + i) / n + offset for i in (0, 1, 0))
    x, y, z = np.ix_(*axes)
    medium = np.zeros(tuple(map(len, axes)), np.int32)
    medium[np.broadcast_to(z < -0.88, medium.shape)] = T.LIGAMENT
    medium[np.broadcast_to(z < -1.33, medium.shape)] = T.FAT
    medium[((x**2 + (z + 2.2) ** 2) < 0.5**2) & (abs(y) < 2)] = T.NERVE
    return layout(medium, axes, Tip(mode, closure))


def check(n):
    g = geometry(n, "split", 0.88)
    ref = Conductor(g.wet | (g.labels != 0), g.metal, 1 / n)
    trial = Native(ref)
    gen = np.random.default_rng(8)
    sigma = conductivity_map(g.labels, g.wet, gen.random(g.wet.shape))
    dry = gen.random(g.wet.shape) < 0.015
    for idx, s in enumerate((sigma, np.where(dry, 1e-4 * sigma, sigma), sigma)):
        start = perf_counter()
        b = trial.solve(s)
        elapsed = perf_counter() - start
        start = perf_counter()
        r = ref.solve(s)
        seconds = perf_counter() - start
        err = float(np.abs(b.fractions - r.fractions).sum())
        resistance = abs(b.impedance_ohm / r.impedance_ohm - 1)
        if err > 1e-7 or resistance > 1e-8:
            raise ArithmeticError("Redistributed current")
        yield dict(
            n=n,
            index=idx,
            native_s=elapsed,
            scipy_s=seconds,
            native_iterations=b.iterations,
            scipy_iterations=r.iterations,
            residual=b.error,
            distribution_l1=err,
            relative_impedance=resistance,
        )


class Sparse(Electrical):
    drive_type = Drive


class Original(RFWindow):
    exchange_type = Sparse


def check_pulse(window, device):
    box = Chamber(1 / 3)
    x, y, z = box.xyz
    stock = (abs(x) > 2) & (abs(x) < 5) & (abs(y) < 4) & (z < 0) & (z > -6)
    tip = TARGETS["first"]
    w = window(Access(box, stock, {}), initial=tip, device=device)
    for pos in np.linspace(-1.65, 1.65, 275):
        w.insert.step(Contact((0.0, float(pos), SITE_Z), "blade"), 0.002)
    w.insert.step(tip, w.dt)
    w.refresh()
    w.mount()
    for i in range(88):
        w.move(tip, closure_mm=(i + 1) / 100)
    for _ in range(42):
        w.move(tip, power_w=20.0)
    r = w.unload()
    w.report()
    return dict(solver_s=w.transfer.wall_s, **r)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    library()
    fixed = [x for n in (3, 6, 12) for x in check(n)]
    ref = check_pulse(Original, args.device)
    fast = check_pulse(RFWindow, args.device)
    for d in (ref, fast):
        if d["current"]["evaluations"] != 3:
            raise ArithmeticError("Unexpected update count for the short pulse")
    for key in ("latent_bleed_ml_min", "nerve_dose", "electrical_j"):
        if abs(ref[key] - fast[key]) > 1e-8:
            raise ArithmeticError(key)
    for key in ("tissue_j", "solid_vapor_j", "liquid_vapor_j"):
        if abs(ref["energy"][key] - fast["energy"][key]) > 1e-8:
            raise ArithmeticError(key)
    with args.out.open("x") as f:
        json.dump(
            dict(
                schema="drillbench.rf-solve/1",
                fixed=fixed,
                reference=ref,
                accelerated=fast,
            ),
            f,
            allow_nan=False,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
