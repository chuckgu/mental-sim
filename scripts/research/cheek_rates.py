"""What the robots for cheek-vessels/1 know about skin in general, and where from.

Measured on sixteen patients who serve for nothing else, as the robots would meet them.
One weak shot goes where the skin is plain and one over a nest of vessels. Then the dose
that burns this nest is looked for: of the first shot, of a second one as soon as the
laser is ready and the skin is warm again, and of a third one after the blood has come
back. Coolant comes before and after the light, and for the first shot also before it
alone. `fit` makes the `Rates` of `cheek_policy` from that, which have fewer digits.
Doses are those on the display of the laser.
"""

from argparse import ArgumentParser
from dataclasses import replace
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from drillbench.face.cheek import SIZE_MM, draw
from drillbench.face.cheek_vessels import (
    BURNT,
    DEEP_UM,
    PLAN,
    Cheek,
    Command,
    Shot,
    machine,
    resized,
)
from drillbench.skin import Beam

from . import cheek_policy as policy

PATIENTS = 16
SOURCE = 2027, 0  # seed of the draw
STEP = 1.15  # from dose to dose until one burns and one does not
FINE = 1.08  # between those two at the end
PAUSES_S = PLAN.recharge_s, policy.RATES.clot_s + 1.5  # from shot to shot
GUESS = 0.85, 0.95  # of the first burning dose, for the later ones
AFTER_S = 5.0  # the damage is read, for the heat of the vessels goes on burning


def mole(case, at):
    """Whether light falls on one."""
    far = (math.hypot(at[0] - s.x_mm, at[1] - s.y_mm) for s in case.spots)
    return any(d < policy.RIM_MM + s.radius_mm for d, s in zip(far, case.spots))


def rising(tell, want, guess):
    """The dose with which `tell` comes up to `want`, in J/cm2."""
    low = high = None  # each a dose and what it does
    dose = guess
    while not (low and high) or high[0] / low[0] > FINE:
        does = tell(dose)
        low, high = (low, (dose, does)) if does >= want else ((dose, does), high)
        if low and high:
            dose = math.sqrt(low[0] * high[0])
        else:
            dose = low[0] * STEP if low else high[0] / STEP
    part = (want - low[1]) / (high[1] - low[1])
    return low[0] * (high[0] / low[0]) ** part


def ordinary(sight):
    """Plain skin for a weak shot, away from vessels and dark spots."""
    crowd = ndimage.gaussian_filter(sight.red, 0.7 / policy.PIXEL_MM)
    beam = policy.disc(policy.RIM_MM)
    darkest = ndimage.maximum_filter(sight.dark, footprint=beam)
    bad = abs(sight.dark - sight.usual) / 0.05 + crowd / max(crowd.max(), 1e-9)
    bad += np.maximum(darkest - sight.usual, 0.0) / 0.1
    bad[np.maximum(abs(sight.x), abs(sight.y)) > policy.MIDDLE_MM] = np.inf
    j, i = np.unravel_index(np.argmin(bad), bad.shape)
    return float(sight.x[j, i]), float(sight.y[j, i])


class Bench:
    """One patient on whom every dose may be tried, for the skin is made new."""

    def __init__(self, case, device):
        self.case, self.skin = case, machine(case, device)
        self.sight = policy.Sight(Cheek(case, engine=self.skin).observe().image)

    def weak(self, at):
        """How dark the skin is there, and how warm a weak shot makes it."""
        self.skin.reset()
        env = Cheek(self.case, engine=self.skin)
        env.hand[:] = at
        before = env.observe().heat
        o = env.step(Command(shot=Shot(policy.TEST_J_CM2, policy.PULSE_MS)))
        warm_c = policy.warmed(before, o.heat, self.sight.far(*at))
        return dict(here=round(self.sight.here(*at), 4), warm_c=round(warm_c, 3))

    def _squares(self, at):
        """Temperature of every square millimetre in the beam."""
        n = round(SIZE_MM)
        each = resized(self.skin.surface_c(DEEP_UM), n)
        x = np.arange(n) + 0.5 - SIZE_MM / 2
        return each[np.hypot(x - at[0], x[:, None] - at[1]) < policy.EDGE_MM]

    def shots(
        self,
        at,
        doses,
        *,
        pulse_ms=policy.PULSE_MS,
        spray_ms=policy.SPRAY_MS,
        after_ms=policy.AFTER_MS,
    ):
        """One after the other on the same place. What was done to the worst square
        millimetre and to the vessels, and how much warmer than at first the warmest was
        before the last."""
        self.skin.reset()
        env = Cheek(self.case, engine=self.skin)  # for the blood that comes back
        rest_c = self._squares(at).mean()

        def live(seconds):
            env.owed_s = seconds
            env._live()

        for dose, pause_s in zip(doses, (0.0, *PAUSES_S)):
            if pause_s:
                live(start + pause_s - self.skin.time_s)
                while self._squares(at).min() < rest_c - policy.CHILL_C:
                    live(policy.PAUSE_S)
            start = self.skin.time_s
            warm = self._squares(at).max() - rest_c
            if spray_ms:
                env._cool(spray_ms, at)
                self.skin.wait(policy.DELAY_MS / 1e3)
            beam = Beam(PLAN.beam_mm, dose * self.case.output, at)
            env._light(beam, pulse_ms)
            env.lit_s = self.skin.time_s
            if after_ms:
                env._cool(after_ms, at)
            env._look()
        live(AFTER_S)
        env._look()
        return dict(
            burnt=float(env.burnt.max()),
            frozen=float(env.frozen.max()),
            closed=env.closed,
            warm_c=float(warm),
        )


def measure(case, device):
    """What one patient teaches, or nothing if there is a mole in every beam."""
    at = next((tuple(map(float, n)) for n in case.nests if not mole(case, n)), None)
    if at is None:
        return None
    # Without the others, for that is a third of the work.
    one = dict(nests=(at,), length_mm=case.length_mm / len(case.nests))
    bench = Bench(replace(case, **one), device)
    darkest = bench.sight.shade[bench.sight.far(*at) < policy.EDGE_MM].max()
    line = policy.RATES.light + policy.RATES.dark * darkest
    doses, burns, rises = [], [], []
    for share in (1.0, *GUESS):
        did = []

        def burnt(dose):
            did.append(bench.shots(at, [*doses, dose]))
            return did[-1]["burnt"]

        guess = share * (burns[0] if burns else 1 / max(line, 0.02))
        dose = rising(burnt, BURNT, guess)
        burns.append(round(dose, 3))
        rises.append(round(did[0]["warm_c"], 2))  # the shots before are the same
        doses.append(policy.RATES.share * dose)
    alone = rising(
        lambda dose: bench.shots(at, [dose], after_ms=0)["burnt"], BURNT, 0.8 * burns[0]
    )
    return dict(
        at_mm=[round(v, 3) for v in at],
        chart=case.chart,
        pigment=round(case.pigment * case.tan, 4),
        output=case.output,
        place=bench.weak(at),
        plain=bench.weak(ordinary(bench.sight)),
        darkest=round(float(darkest), 4),
        burns=burns,
        rises_c=rises,
        burns_without=round(alone, 3),
    )


def fit(rows):
    """`Rates` from what the patients taught, and how far single places are from them,
    in percent."""
    darkest = np.array([r["darkest"] for r in rows])
    burns = np.array([r["burns"] for r in rows])
    rises = np.array([r["rises_c"] for r in rows])

    def miss(model):
        return lambda p: np.log(np.maximum(model(p), 1e-3) * burns[:, 0])

    line = least_squares(miss(lambda p: p[0] + p[1] * darkest), (0.0, 0.1))
    light, dark = line.x
    test = {}
    for spot in "place", "plain":
        here, warm = (np.array([r[spot][k] for r in rows]) for k in ("here", "warm_c"))
        part, more = warm / policy.TEST_J_CM2, dark * (darkest - here)
        test[spot] = least_squares(miss(lambda p: part / p[0] + more), (60.0,))
    warm, lost = rises[:, 1:].ravel(), 1 - (burns[:, 1:] / burns[:, :1]).ravel()
    slope = warm @ lost / (warm @ warm)
    off = (1 - slope * warm) / (1 - lost) - 1
    found = {}
    for r in rows:
        found.setdefault(r["chart"], []).append(math.log(r["burns"][0]))
    mean = {k: float(np.mean(v)) for k, v in sorted(found.items())}  # I, II, III
    chart_off = [a - mean[k] for k, v in found.items() for a in v]
    return dict(
        warm_c=float(test["place"].x[0]),
        dark=float(dark),
        light=float(light),
        chart=[[k, math.exp(v)] for k, v in mean.items()],
        heat_c=float(1 / slope),
        sd_percent=dict(
            weak_shot=100 * float(test["place"].fun.std(ddof=1)),
            weak_shot_elsewhere=100 * float(test["plain"].fun.std(ddof=1)),
            colour=100 * float(line.fun.std(ddof=2)),
            chart=100 * float(np.std(chart_off)),
            later_shots=100 * float(off.std(ddof=1)),
        ),
        # How much more the skin stands with coolant after the light as well.
        gain=[round(r["burns"][0] / r["burns_without"], 3) for r in rows],
        places=len(rows),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="a file of JSON lines, continued if there")
    p.add_argument("--table", type=Path, help="a file for the patients and the fit")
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
        row = measure(case, args.device)
        if row is None:
            print(f"{k}: a mole in every beam", flush=True)
            continue
        rows.append(dict(patient=k, **row))
        with args.out.open("a") as f:
            f.write(json.dumps(rows[-1], allow_nan=False) + "\n")
        said = [f"{b:.1f} at +{t:.0f} C" for b, t in zip(row["burns"], row["rises_c"])]
        said.append(f"without coolant after it {row['burns_without']:.1f}")
        seconds = perf_counter() - start
        print(f"{k} {row['chart']}: burns at {', '.join(said)} ({seconds:.0f} s)")
    found = fit(rows)
    print(json.dumps(found, indent=1))
    if args.table:
        drawn = dict(patients=PATIENTS, source=SOURCE)
        table = dict(drawn=drawn, fit=found, patients=rows)
        args.table.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
