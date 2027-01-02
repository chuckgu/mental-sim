"""How much room there is between closing the vessels of a cheek and burning it.

The dose that burns half of the epidermis under one square millimetre, and the dose that
closes three quarters of the vessels below, for one shot on skin at rest. The patients
are those who serve for the constants of the robots, each with one nest of vessels. Three
of them are shot with every setting, and all others as the robots do and as a clinic
does. The display of the laser is made right, and so the doses are those on the skin.
"""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from drillbench.face.cheek import draw, skin
from drillbench.face.cheek_vessels import BURNT, ENOUGH, FROZEN, TASK

from . import cheek_policy as policy
from .cheek_rates import PATIENTS, SOURCE, Bench, mole, rising

THREE = 1, 6, 7  # light, medium, and as dark as skin type III may be
CLINIC = 30, 10  # ms before and after the light, as one of two devices in PMC13773088
SPRAYS = (  # ms before and after the light
    *((0, 0), (20, 0), (30, 0), (50, 0), (80, 0), (100, 0)),
    *((30, 10), (30, 30), (50, 50), (80, 50), (100, 50)),
)
PULSES_MS = 6.0, 20.0  # besides the one of the robots, with their sprays
GUESS = 14.0, 15.0  # J/cm2, that burn and that close


def settings(all_):
    """Pulse, and coolant before and after it."""
    usual = policy.SPRAY_MS, policy.AFTER_MS
    if not all_:
        return [(policy.PULSE_MS, *s) for s in (usual, CLINIC)]
    found = [(policy.PULSE_MS, *s) for s in SPRAYS]
    return found + [(ms, *usual) for ms in PULSES_MS]


def windows(bench, at, chosen):
    """One row for every setting."""
    burns, closes = GUESS
    for pulse_ms, spray_ms, after_ms in chosen:
        how = dict(pulse_ms=pulse_ms, spray_ms=spray_ms, after_ms=after_ms)
        seen = {}

        def tell(what):
            def told(dose):
                if dose not in seen:
                    seen[dose] = bench.shots(at, [dose], **how)
                return seen[dose][what]

            return told

        burns = rising(tell("burnt"), BURNT, burns)
        closes = rising(tell("closed"), ENOUGH, closes)
        safe = bench.shots(at, [policy.RATES.share * burns], **how)
        yield how | dict(
            burns_j_cm2=round(burns, 2),
            closes_j_cm2=round(closes, 2),
            room=round(burns / closes, 3),
            closed_at_share=round(safe["closed"], 3),
            frozen=round(safe["frozen"], 3),
        )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="JSON file")
    p.add_argument("--patient", type=int, nargs="*", help="numbers, or all")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    cases, body = draw(PATIENTS, list(SOURCE)), []
    for k in args.patient or range(PATIENTS):
        at = next((n for n in cases[k].nests if not mole(cases[k], n)), None)
        if at is None:
            continue
        long_mm = cases[k].length_mm / len(cases[k].nests)
        case = replace(cases[k], nests=(at,), length_mm=long_mm, output=1.0)
        bench, rows = Bench(case, args.device), []
        under = bench.sight.far(*at) < policy.EDGE_MM
        pigment, _ = skin(case, policy.PIXEL_MM)
        person = dict(
            patient=k,
            chart=case.chart,
            pigment=round(float(pigment[under].mean()), 4),
            darkest=round(float(policy.each(pigment)[under].max()), 4),
            epidermis_um=round(1e3 * case.epidermis_mm),
            vessels_mm=round(long_mm, 1),
        )
        print(json.dumps(person), flush=True)
        start = perf_counter()
        for row in windows(bench, at, settings(k in THREE)):
            rows.append(row)
            print(json.dumps(row), f"{perf_counter() - start:.0f} s", flush=True)
            start = perf_counter()
        body.append(person | dict(rows=rows))
    limits = dict(burnt=BURNT, closed=ENOUGH, frozen=FROZEN, share=policy.RATES.share)
    told = dict(task=TASK, delay_ms=policy.DELAY_MS, **limits, patients=body)
    args.out.write_text(json.dumps(told, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
