"""What the robots for cheek-vessels/1 know about skin in general, and where from.

Measured on sixteen patients who serve for nothing else, as the robots would meet them.
A weak shot goes where the skin is plain. Then, over two nests of vessels, the dose that
burns is looked for: of the first shot, of a second one as soon as the laser is ready
again, and of a third one after the blood has come back. `fit` makes the `Rates` of
`cheek_policy` from that. Doses are those on the display of the laser.
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from drillbench.face.cheek import SIZE_MM, draw, patch
from drillbench.face.cheek_vessels import (
    BURNT,
    DEEP_UM,
    NM,
    PLAN,
    Cheek,
    Command,
    Shot,
)
from drillbench.skin import Beam, Laser, Spray

from . import cheek_policy as policy

PATIENTS = 16
SOURCE = 2027, 0  # seed of the draw
NESTS = 2  # of each patient
STEP = 1.25  # from dose to dose until one burns and one does not
FINE = 1.03  # between those two at the end
PAUSES_S = PLAN.recharge_s, policy.RATES.clot_s + 1.5  # from shot to shot
GUESS = 0.85, 0.95  # of the first burning dose, for the later ones
AFTER_S = 0.3  # the damage of a shot is read
TYPES = "I", "II", "III", "IV", "V"


class Bench:
    """One patient on whom every dose may be tried, for the skin is made new."""

    def __init__(self, case, device):
        seed = case.seed % (1 << 30)
        self.case = case
        self.skin = Laser(patch(case), wavelength_nm=NM, device=device, seed=seed)
        self.sight = policy.Sight(Cheek(case, engine=self.skin).observe().image)

    def weak(self):
        """How dark the skin is where a robot tries its weak shot, and its warmth."""
        at = self.sight.plain()
        self.skin.reset()
        env = Cheek(self.case, engine=self.skin)
        env.hand[:] = at
        o = env.step(Command(shot=Shot(policy.TEST_J_CM2, policy.PULSE_MS)))
        return float(self.sight.dark[self.sight.far(*at) < 1].mean()), policy.warmth(o)

    def mole(self, at):
        """Whether light falls on one."""
        far = (math.hypot(at[0] - s.x_mm, at[1] - s.y_mm) for s in self.case.spots)
        return any(
            d < policy.RIM_MM + s.radius_mm for d, s in zip(far, self.case.spots)
        )

    def _squares(self, at):
        """Temperature of every square millimetre in the beam."""
        n = round(SIZE_MM)
        skin = self.skin.surface_c(DEEP_UM)
        each = skin.reshape(n, len(skin) // n, n, -1).mean((1, 3))
        x = np.arange(n) + 0.5 - SIZE_MM / 2
        return each[np.hypot(x - at[0], x[:, None] - at[1]) < policy.EDGE_MM]

    def shots(self, at, doses):
        """One after the other on the same place. Burnt share of the worst square
        millimetre, and how much warmer than at first the warmest was before the last.
        """
        self.skin.reset()
        env = Cheek(self.case, engine=self.skin)  # for the blood that comes back
        rest = self._squares(at).mean()
        spray = Spray(policy.SPRAY_MS, policy.DELAY_MS)
        for dose, pause_s in zip(doses, (0.0, *PAUSES_S)):
            if pause_s:
                env.owed_s = start + pause_s - self.skin.time_s
                env._live()
            start = self.skin.time_s
            warm = self._squares(at).max() - rest
            beam = Beam(PLAN.beam_mm, dose * self.case.output, at)
            self.skin.fire(beam, policy.PULSE_MS, spray)
            env._clot(at)
            self.skin.wait(AFTER_S)
            env._look()
        return float(env.burnt.max()), float(warm)

    def limit(self, at, before, guess):
        """The dose that burns after these shots, and how warm it was before it."""
        low = high = None
        dose = guess
        while not (low and high) or high / low > FINE:
            burnt, warm = self.shots(at, [*before, dose])
            low, high = (low, dose) if burnt >= BURNT else (dose, high)
            if low and high:
                dose = math.sqrt(low * high)
            else:
                dose = low * STEP if low else high / STEP
        return dose, warm


def measure(case, device):
    """Rows of one patient, one for each nest."""
    bench = Bench(case, device)
    here, warm_c = bench.weak()
    rows = []
    for at in case.nests[:NESTS]:
        at = tuple(map(float, at))
        darkest = bench.sight.dark[bench.sight.far(*at) < policy.EDGE_MM].max()
        line = policy.RATES.light + policy.RATES.dark * darkest
        doses, burns, rises = [], [], []
        for share in (1.0, *GUESS):
            guess = share * (burns[0] if burns else 1 / max(line, 0.02))
            dose, rise = bench.limit(at, doses, guess)
            burns.append(round(dose, 3))
            rises.append(round(rise, 2))
            doses.append(policy.RATES.share * dose)
        rows.append(
            dict(
                at_mm=[round(v, 3) for v in at],
                chart=case.chart,
                pigment=round(case.pigment * case.tan, 4),
                output=case.output,
                mole=bench.mole(at),
                here=round(here, 4),
                warm_c=round(warm_c, 3),
                darkest=round(float(darkest), 4),
                burns=burns,
                rises_c=rises,
            )
        )
    return rows


def fit(rows):
    """`Rates` from the rows without a mole, and how far single places are from them, in
    percent."""
    rows = [r for r in rows if not r["mole"]]
    here, darkest, warm = (
        np.array([r[k] for r in rows]) for k in ("here", "darkest", "warm_c")
    )
    burns = np.array([r["burns"] for r in rows])
    rises = np.array([r["rises_c"] for r in rows])
    part = warm / policy.TEST_J_CM2

    def miss(model):
        return lambda p: np.log(np.maximum(model(p), 1e-3) * burns[:, 0])

    line = least_squares(miss(lambda p: p[0] + p[1] * darkest), (0.0, 0.1))
    light, dark = line.x
    test = least_squares(miss(lambda p: part / p[0] + dark * (darkest - here)), (60.0,))
    n = np.broadcast_to(np.arange(burns.shape[1]), burns.shape)
    left = burns / burns[:, :1]
    later = n > 0
    terms = np.stack([rises[later], n[later]], axis=1)
    (slope, wear), *_ = np.linalg.lstsq(terms, 1 - left[later], rcond=None)
    off = (1 - terms @ (slope, wear)) / left[later] - 1
    found = {}
    for r in rows:
        found.setdefault(TYPES.index(r["chart"]), []).append(math.log(r["burns"][0]))
    mean = {k: float(np.mean(v)) for k, v in sorted(found.items())}
    # A type that nobody had is taken to be like its neighbours.
    chart = np.exp(np.interp(range(len(TYPES)), list(mean), list(mean.values())))
    chart_off = [a - mean[k] for k, v in found.items() for a in v]
    return dict(
        warm_c=float(test.x[0]),
        dark=float(dark),
        light=float(light),
        chart=[[k, float(v)] for k, v in zip(TYPES, chart)],
        heat_c=float(1 / slope),
        wear=float(wear),
        sd_percent=dict(
            weak_shot=100 * float(test.fun.std(ddof=1)),
            colour=100 * float(line.fun.std(ddof=2)),
            chart=100 * float(np.std(chart_off)),
            later_shots=100 * float(off.std(ddof=2)),
        ),
        places=len(rows),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="a file of JSON lines, continued if there")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    rows = []
    if args.out.exists():
        rows = [json.loads(line) for line in args.out.read_text().splitlines()]
    done = {r["patient"] for r in rows}
    for k, case in enumerate(draw(PATIENTS, list(SOURCE))):
        if k in done:
            continue
        start = perf_counter()
        new = [dict(patient=k, **r) for r in measure(case, args.device)]
        rows += new
        with args.out.open("a") as f:
            f.writelines(json.dumps(r, allow_nan=False) + "\n" for r in new)
        for r in new:
            said = ", ".join(
                f"{b:.1f} at +{t:.0f} C" for b, t in zip(r["burns"], r["rises_c"])
            )
            print(f"{k} {r['chart']}{' mole' * r['mole']}: burns at {said}", flush=True)
        print(f"  {perf_counter() - start:.0f} s", flush=True)
    print(json.dumps(fit(rows), indent=1))


if __name__ == "__main__":
    main()
