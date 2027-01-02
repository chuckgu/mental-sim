"""The dose that burns plain skin under coolant, against what people stood.

Skin without vessels, in the middle of the beam: one column of cells, with the film of
`drillbench/skin/film.py`. Burnt means that half of the epidermis is over Omega 1. First
the trials of Tunnell (2000, 2003), with three groups of skin. Then the laser, the beam
and the sprays of Dick (2026), for skin of the types I to IV. Then the same shot several
times on one place, for damage adds up. Last, how cold skin gets when it is sprayed
again and again, and no light comes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from drillbench.skin.body import Body
from drillbench.skin.film import FROZEN_C, Coolant, Film
from drillbench.skin.heat import AIR, Boundary, Heat
from drillbench.skin.materials import THERMAL
from drillbench.skin.patch import STACK

from . import skin_film
from .skin_epidermis import HZ, central, pencil
from .skin_response import Source
from .skin_spectrum import RECIPES

EPIDERMIS_MM, BASAL_RATIO = 0.07, 3.0
HALF = 0.5
FINE = 1.01  # between a dose that burns and one that does not
AFTER_S = 0.3  # the skin is watched, for the film may outlast the light
# Tunnell: 585 nm, 1.5 ms, 5 mm, light 10 ms after the spray.
TUNNELL = dict(nm=585, beam_mm=5.0), dict(pulse_ms=1.5, delay_ms=10.0)
SPRAYS_MS = 0, 20, 40, 50, 100, 200, 300
# Dick: 595 nm, 7 mm, 30 and 40 ms, light 20 ms after a spray of 30 ms, and 10 ms of
# coolant after it. Besides that the sprays of the robots, and no coolant.
DICK = dict(nm=595, beam_mm=7.0)
PULSES_MS = 30.0, 40.0
BOTH_MS = (0, 0), (30, 0), (30, 10), (80, 50)
PIGMENTS = 0.010, 0.015, 0.020, 0.023, 0.030, 0.036, 0.045, 0.060
BLOOD = 0.0131  # of the dermis, in the cheek
# The shot of the laser robots, so many times, and every time on skin that has rested.
ROBOT_MS = 40.0, 80, 50
OFTEN = 1, 2, 3, 4, 5, 6, 8
FINER = 1.004
# Sprays one after the other on skin that lies on a warm body.
REST_C = 33.0
EVERY_S, TIMES = (1.0, 5.0, 10.0, 20.0), 8
AGAIN_MS = 30, 50, 80


class Column:
    """The middle of a beam on skin that is the same everywhere."""

    def __init__(self, nm, beam_mm, pigment, blood, device):
        dose, mesh, self.cells, _ = pencil(
            nm, EPIDERMIS_MM, pigment, BASAL_RATIO, device, dermal_blood=blood
        )
        self.dose_j = central(dose, beam_mm)[:, None, None] * (HZ / 10) ** 2
        self.heat = Heat(mesh, device="cpu", boiling_c=100)
        self.film = Coolant(self.heat, Film(), AIR)

    def spray(self, ms):
        self.film.spread(1.0)
        self.heat.advance(ms / 1e3, film=self.film)
        self.film.stop()

    def shares(self, j_cm2, pulse_ms, spray_ms, after_ms=0.0, delay_ms=20.0, times=1):
        """Of the epidermis, burnt and frozen after so many of these shots."""
        self.heat.reset()
        self.film.reset()
        if spray_ms:
            self.spray(spray_ms)
            self.heat.advance(delay_ms / 1e3, film=self.film)
        light = Source(self.dose_j * j_cm2, "cpu")
        self.heat.advance(pulse_ms / 1e3, film=self.film, light=light, parts=20)
        if after_ms:
            self.spray(after_ms)
        self.heat.advance(AFTER_S, film=self.film)
        history = self.heat.history.numpy()[self.cells]
        cold = self.heat.initial_c + history[:, 1] <= FROZEN_C
        return float((times * history[:, 2] >= 1).mean()), float(cold.mean())

    def burns(self, *how, fine=FINE, **more):
        """The dose that does, in J/cm2."""
        low, high = 0.5, 200.0
        while high / low > fine:
            dose = (low * high) ** 0.5
            if self.shares(dose, *how, **more)[0] >= HALF:
                high = dose
            else:
                low = dose
        return round((low * high) ** 0.5, 2)


def tunnell(device):
    out = []
    for pigment, blood in RECIPES[4.0][1]:
        skin = Column(**TUNNELL[0], pigment=pigment, blood=blood, device=device)
        for ms in SPRAYS_MS:
            out.append(
                dict(
                    pigment=pigment,
                    dermal_blood=blood,
                    spray_ms=ms,
                    burns_j_cm2=skin.burns(spray_ms=ms, **TUNNELL[1]),
                    frozen=round(skin.shares(1.0, spray_ms=ms, **TUNNELL[1])[1], 2),
                )
            )
    return out


def dick(device):
    out = []
    for pigment in PIGMENTS:
        skin = Column(**DICK, pigment=pigment, blood=BLOOD, device=device)
        for pulse_ms in PULSES_MS:
            for before, after in BOTH_MS:
                out.append(
                    dict(
                        pigment=pigment,
                        pulse_ms=pulse_ms,
                        spray_ms=before,
                        after_ms=after,
                        burns_j_cm2=skin.burns(pulse_ms, before, after),
                    )
                )
    return out


def often(device):
    out = []
    for pigment in PIGMENTS:
        skin = Column(**DICK, pigment=pigment, blood=BLOOD, device=device)
        burns = [skin.burns(*ROBOT_MS, times=n, fine=FINER) for n in OFTEN]
        out.append(dict(pigment=pigment, shots=OFTEN, burns_j_cm2=burns))
    return out


def again():
    """How warm the surface is before the next spray, and what the cold has killed."""
    body, out = Body(), []
    edges = np.cumsum([layer.thickness_mm for layer in STACK[:-1]])
    flows = [body.flow_per_s.get(layer.name, 0.0) for layer in STACK]
    warm = Boundary(AIR.h, REST_C)  # at rest the body sends what the air takes

    def each(values):
        return lambda z: np.array(values)[np.searchsorted(edges, z)]

    heat = [THERMAL[layer.name] for layer in STACK]
    k, c = each([m.k for m in heat]), each([m.capacity for m in heat])
    for every_s in EVERY_S:
        for ms in AGAIN_MS:
            layers = skin_film.fine(body.depth_mm)
            skin = skin_film.Column(
                k, c, REST_C, dz_mm=layers, flow=each(flows), air=warm
            )
            before, dead = [], []
            for n in range(1, TIMES + 1):
                before.append(round(float(skin.heat.temperatures().ravel()[0]), 1))
                skin.spray(ms)
                # Until the film is gone and the skin above zero, or the next spray.
                while skin.film.settle() and skin.heat.elapsed_s < n * every_s - 0.01:
                    skin.go(0.01)
                dead.append(round(skin_film.coldest(skin, edges[0])[0], 2))
                if not skin.film.active:
                    skin.heat.advance(n * every_s - skin.heat.elapsed_s, bath=warm)
            out.append(dict(every_s=every_s, spray_ms=ms, before_c=before, frozen=dead))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    found = dict(epidermis_mm=EPIDERMIS_MM, basal_ratio=BASAL_RATIO, burnt=HALF)
    found |= dict(tunnell=tunnell(a.device), dick=dick(a.device))
    found |= dict(often=often(a.device), again=again())
    text = json.dumps(found, indent=1, allow_nan=False)
    if a.output:
        a.output.write_text(text + "\n")
    else:
        print(text)
