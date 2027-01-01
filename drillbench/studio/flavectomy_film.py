"""The shape of the sac, the ligament and the punch at every decision of an episode.

It is enough to draw every picture that the policy received once more, and to look at
the sac from anywhere else. Lengths are kept to 0.01 mm. The browser reads the same
file, see `web/studio/research/sac.js`.
"""

from dataclasses import asdict
import json
import struct
from types import SimpleNamespace
import zlib

import numpy as np

from .flavectomy import DIM_MM, GLOW, CHAMBER_ML
from .flavum_view import AWAY_MM, View
from .punch import Punch
from .rongeur import Band

FORMAT = "drillbench.flavectomy-film/1"
STEP_MM, STEP_ML = 0.01, 1e-5
AWAY = -32768  # the punch is above everything
JAWS = "open", "closing", "full"


def still(env):
    """All there is to see now, as whole numbers.

    First row, tip and height of the punch, its jaws and the blood. Then for every slice
    the edge of the ligament, how far that is up, how far the footplate holds it up and
    whether a band hangs there. Then the wall and the nerve roots.
    """
    sac = env.sac
    at = [AWAY] * 3 if sac.at is None else np.divide(sac.at, STEP_MM)
    hangs = np.zeros(sac.m)
    hangs[[i for i, _ in sac.hooked()]] = 1
    slices = [sac.cut / STEP_MM, sac.rise / STEP_MM, sac.held / STEP_MM, hangs]
    more = JAWS.index(env.jaws), env.blood_ml / STEP_ML
    places = [sac.wall.ravel() / STEP_MM, sac.cores.ravel() / STEP_MM]
    every = np.concatenate([at, more, *slices, *places])
    return np.clip(np.rint(every), AWAY, 32767).astype("<i2")


def pack(env, stills):
    """A film as bytes: length of the head, head, and what changes between stills."""
    sac, a = env.sac, np.stack(stills)
    band = env.case.band
    head = dict(
        format=FORMAT,
        stills=len(a),
        slices=sac.m,
        nodes=sac.n,
        roots=sac.shape.roots,
        root_mm=sac.shape.root_mm,
        step_mm=STEP_MM,
        step_ml=STEP_ML,
        z_mm=sac.z.tolist(),
        along_mm=sac.shape.along_mm,
        wall_mm=sac.shape.wall_mm,
        roof_mm=round(sac.shape.roof, 4),
        thick_mm=sac.thick,
        side_mm=env.case.side_mm,
        height_mm=env.case.height_mm,
        seed=env.case.seed,
        punch=asdict(sac.punch),
        band=asdict(band) if band else None,
    )
    text = json.dumps(head, separators=(",", ":")).encode()
    change = np.diff(a, axis=0, prepend=np.zeros_like(a[:1])).astype("<i2")
    halves = change.view(np.uint8).reshape(-1, 2).T.tobytes()  # all low bytes first
    return struct.pack("<I", len(text)) + text + zlib.compress(halves, 9)


class Film:
    """A film read back. `picture` draws what the policy saw at a decision."""

    def __init__(self, data):
        size = struct.unpack("<I", data[:4])[0]
        h = self.head = json.loads(data[4 : 4 + size])
        if h["format"] != FORMAT:
            raise ValueError("Not a film of this task")
        halves = np.frombuffer(zlib.decompress(data[4 + size :]), np.uint8)
        change = np.ascontiguousarray(halves.reshape(2, -1).T).view("<i2")
        self.stills = np.cumsum(change.reshape(h["stills"], -1), 0, dtype="<i2")
        self.view = View(h["seed"], h["side_mm"], h["height_mm"])

    def __len__(self):
        return len(self.stills)

    def sac(self, k):
        """What `View` needs to know of the sac."""
        h, v = self.head, self.stills[k].astype(float)
        m = h["slices"]
        cut, rise, held, hangs = v[5 : 5 + 4 * m].reshape(4, m)
        z, punch = np.array(h["z_mm"]), Punch(**h["punch"])
        band = Band(**h["band"]) if h["band"] else None
        mm = h["step_mm"]
        return SimpleNamespace(
            shape=SimpleNamespace(along_mm=h["along_mm"], roof=h["roof_mm"]),
            wall=v[5 + 4 * m :][: 3 * m * h["nodes"]].reshape(m, -1, 3) * mm,
            z=z,
            cut=cut * mm,
            rise=rise * mm,
            held=held * mm,
            thick=h["thick_mm"],
            punch=punch,
            at=None if v[0] == AWAY else tuple(v[:3] * mm),
            slices_of=lambda row: np.flatnonzero(np.abs(z - row) < punch.wide_mm / 2),
            hooked=lambda: [(i, band) for i in np.flatnonzero(hangs)],
        )

    def picture(self, k):
        sac = self.sac(k)
        jaws, blood_ml = self.stills[k][3], self.stills[k][4] * self.head["step_ml"]
        veil = np.exp(-DIM_MM * 2 * AWAY_MM * blood_ml / CHAMBER_ML), GLOW
        return self.view(sac, sac.at, JAWS[jaws], veil)
