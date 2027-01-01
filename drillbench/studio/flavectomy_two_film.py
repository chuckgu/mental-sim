"""The film of version 1 with the place of the lens at every decision."""

import json
import struct

import numpy as np

from . import flavectomy_film as one
from .flavectomy import CHAMBER_ML, DIM_MM, GLOW
from .flavectomy_two import LENSES
from .flavum_view import AWAY_MM
from .underside import SIZE, Underside

FORMAT = "drillbench.flavectomy-film/2"
PLACES = *LENSES, "moving"


def still(env):
    """As before, and behind it where the lens is and which row it looks along."""
    lens = PLACES.index(env.lens), round(env.row / one.STEP_MM)
    return np.append(one.still(env), np.array(lens, "<i2"))


def relabel(film, old, new):
    """The same film under the name of another format."""
    size = struct.unpack("<I", film[:4])[0]
    head = json.loads(film[4 : 4 + size])
    if head["format"] != old:
        raise ValueError("Not a film of this task")
    text = json.dumps(dict(head, format=new), separators=(",", ":")).encode()
    return struct.pack("<I", len(text)) + text + film[4 + size :]


def pack(env, stills):
    return relabel(one.pack(env, stills), one.FORMAT, FORMAT)


class Film(one.Film):
    """A film read back. `picture` draws what the policy saw at a decision."""

    def __init__(self, data):
        super().__init__(relabel(data, FORMAT, one.FORMAT))
        h = self.head
        self.below = Underside(h["seed"], h["side_mm"], h["height_mm"])

    def picture(self, k, place=None):
        """From where the lens was, or from another place."""
        place = place or PLACES[self.stills[k][-2]]
        if place == "moving":
            return np.zeros((SIZE, SIZE, 3), np.uint8)
        if place == "above":
            return super().picture(k)
        sac, row = self.sac(k), self.stills[k][-1] * self.head["step_mm"]
        jaws, blood_ml = self.stills[k][3], self.stills[k][4] * self.head["step_ml"]
        veil = np.exp(-DIM_MM * 2 * AWAY_MM * blood_ml / CHAMBER_ML), GLOW
        return self.below(sac, row, sac.at, one.JAWS[jaws], veil)
