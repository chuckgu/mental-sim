"""What the robots for cheek-vessels/1 know about skin in general, and where from.

Measured at two places on each of sixteen patients who serve for nothing else: how dark
the robot's eye sees the skin, how warm it is after a weak shot, at which dose one shot
burns it, and at which dose a second one does while it is still warm from the first.
`fit` makes the `Rates` of `cheek_policy` from that. Doses are those on the display of
the laser.
"""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from drillbench.face.cheek import draw, patch
from drillbench.face.cheek_vessels import BURNT, NM, PLAN, Cheek, Command, Shot
from drillbench.skin import Beam, Laser, Spray

from . import cheek_policy as policy

PATIENTS = 16
SOURCE = 2027, 0  # seed of the draw
PLACES = 2
LEAST, MOST = 5.0, 45.0  # J/cm2. Between them the burning dose is looked for,
FINE = 1.02  # down to this ratio
AFTER_S = 0.3
AGAIN_S = 3.0  # from the first shot to the second


def place(case, random):
    """Somewhere on the skin. No mole lies in the beam."""
    while True:
        x, y = random.uniform(-policy.MIDDLE_MM, policy.MIDDLE_MM, 2)
        if all(
            math.hypot(x - s.x_mm, y - s.y_mm) > policy.RIM_MM + s.radius_mm + 0.4
            for s in case.spots
        ):
            return float(x), float(y)


class Bench:
    """One patient on whom every dose may be tried, for the skin is made new."""

    def __init__(self, case, skin):
        self.case, self.skin = case, skin

    def warmth(self, at):
        """Readings after the weak shot, as the robot gets them."""
        self.skin.reset()
        env = Cheek(self.case, engine=self.skin)
        env.hand[:] = at
        o = env.step(Command(shot=Shot(policy.TEST_J_CM2, policy.PULSE_MS)))
        return policy.warmth(o)

    def shots(self, at, doses):
        """One after the other on the same place. Burnt share of the worst square
        millimetre, and how much warmer than at first the skin was before the last."""
        self.skin.reset()
        env = Cheek(self.case, engine=self.skin)
        env.hand[:] = at
        rest = warm = env.gauge()
        for k, dose in enumerate(doses):
            if k:
                self.skin.wait(AGAIN_S - AFTER_S)
                warm = env._surface_c(env.hand, False, times=10)
            beam = Beam(PLAN.beam_mm, dose * self.case.output, at)
            spray = Spray(policy.SPRAY_MS, policy.DELAY_MS)
            self.skin.fire(beam, policy.PULSE_MS, spray)
            self.skin.wait(AFTER_S)
        env._look()
        return float(env.burnt.max()), warm - rest

    def limit(self, at, before=(), high=MOST):
        """The dose that burns, after these shots."""
        low = LEAST
        while high / low > FINE:
            dose = math.sqrt(low * high)
            burnt, _ = self.shots(at, [*before, dose])
            low, high = (low, dose) if burnt >= BURNT else (dose, high)
        return math.sqrt(low * high)


def measure(case, random, device):
    """Rows of one patient."""
    seed = case.seed % (1 << 30)
    bench = Bench(case, Laser(patch(case), wavelength_nm=NM, device=device, seed=seed))
    sight = policy.Sight(Cheek(case, engine=bench.skin).observe().image)
    rows = []
    for _ in range(PLACES):
        at = place(case, random)
        burns = bench.limit(at)
        first = [policy.RATES.share * burns]
        _, rise = bench.shots(at, [*first, LEAST])
        again = bench.limit(at, first, 1.05 * burns)
        far = sight.far(*at)
        rows.append(
            dict(
                at_mm=[round(v, 3) for v in at],
                chart=case.chart,
                pigment=round(case.pigment * case.tan, 4),
                output=case.output,
                here=round(float(sight.dark[far < 1.0].mean()), 4),
                darkest=round(float(sight.dark[far < policy.RIM_MM].max()), 4),
                usual=round(float(np.median(sight.dark[sight.inside])), 4),
                warm_c=round(bench.warmth(at), 3),
                burns=round(burns, 3),
                rise_c=round(rise, 2),
                again=round(again, 3),
            )
        )
    return rows


def fit(rows):
    """`Rates` from the rows, and how far single places are from them, in percent."""
    warm, here, darkest, burns, rise, again = (
        np.array([r[k] for r in rows])
        for k in ("warm_c", "here", "darkest", "burns", "rise_c", "again")
    )
    part = warm / policy.TEST_J_CM2

    def miss(model):
        return lambda p: np.log(np.maximum(model(p), 1e-3) * burns)

    line = least_squares(miss(lambda p: p[0] + p[1] * darkest), (0.0, 0.1))
    dark = line.x[1]
    test = least_squares(miss(lambda p: part / p[0] + dark * (darkest - here)), (60.0,))
    heat = least_squares(lambda p: 1 - rise / p[0] - again / burns, (90.0,))
    types = {}
    for r in rows:
        types.setdefault(r["chart"], []).append(math.log(r["burns"]))
    return dict(
        warm_c=float(test.x[0]),
        dark=float(dark),
        light=float(line.x[0]),
        chart={k: math.exp(np.mean(v)) for k, v in sorted(types.items())},
        heat_c=float(heat.x[0]),
        sd_percent=dict(
            weak_shot=100 * float(test.fun.std(ddof=1)),
            colour=100 * float(line.fun.std(ddof=2)),
            chart=100
            * float(np.std([a - np.mean(v) for v in types.values() for a in v])),
            second_shot=100 * float((heat.fun * burns / again).std()),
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
        new = measure(case, np.random.default_rng([*SOURCE, k]), args.device)
        rows += (new := [dict(patient=k, **r) for r in new])
        with args.out.open("a") as f:
            f.writelines(json.dumps(r, allow_nan=False) + "\n" for r in new)
        burns = ", ".join(
            f"{r['burns']:.1f} after {r['warm_c']:.1f} C,"
            f" {r['again'] / r['burns']:.2f} of it when {r['rise_c']:.0f} C warmer"
            for r in new
        )
        print(f"{k} {case.chart}: {burns}, {perf_counter() - start:.0f} s", flush=True)
    print(json.dumps(fit(rows), indent=1))


if __name__ == "__main__":
    main()
