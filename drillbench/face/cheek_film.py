"""The film of an operation on the cheek: everything that a replay shows.

The recorded commands are given once more to the same skin. What is kept besides changes
nothing, so the operation goes as before, and that is checked. For every shot the film
holds the heat in a cut through the middle of the beam, over the first 100 ms, and the
heat in the walls of all vessels.
"""

import json
import math
import struct
import zlib

import numpy as np

from .cheek import REACH_MM, SIZE_MM, skin
from .cheek_vessels import BURNT, COLOURS, PLAN, Cheek, Command, Report, Shot

FORMAT = "mental-sim.cheek-film/1"
WIDE_MM, DEEP_MM = 8.0, 1.6  # of the cut
STEP_X, STEP_Z = 2, 2  # cells of the cut that make one of the film
LOW_C, STEP_C = -40.0, 0.75  # of one byte of temperature
AFTER_MS = 0, 10, 30, 100, 300  # the walls are read so long after the light


def warmth(values):
    """Temperature in one byte."""
    return np.clip(np.rint((values - LOW_C) / STEP_C), 0, 255).astype(np.uint8)


class Filmed(Cheek):
    """The same operation under a second camera."""

    def __init__(self, case, **more):
        self.shots, self.stills = [], []
        super().__init__(case, **more)
        rings = self.skin.damage()["wall"].samples
        self.rings = dict(segment=rings.segment, xyz_mm=rings.xyz_mm[:, ::2])
        self._still()

    def _still(self):
        photo = self.skin.picture(COLOURS, rays=32 << 20, seed=11 + len(self.stills))
        width = round(0.1 / photo.pixel_mm[0])
        seen = np.moveaxis(photo.integrated(width).diffuse, 0, -1)
        self.stills.append(np.clip(np.rint(seen * 320), 0, 255).astype(np.uint8))

    def _light(self, beam, pulse_ms, spray):
        x, y = beam.center_mm
        half, edge = WIDE_MM / 2, SIZE_MM / 2 - 1e-6
        x = min(max(x, half - edge), edge - half)
        line = (x - half, y), (x + half, y)
        pulse = self.skin.fire(beam, pulse_ms, spray, section=line)
        self.shots.append(dict(pulse=pulse, line=line, walls=[], at=self.skin.time_s))
        self._walls()

    def _walls(self):
        rings = self.skin.damage()["wall"].samples
        self.shots[-1]["walls"].append(rings.temperature_c[:, ::2])

    def _surface_c(self, at, film):
        shots = self.shots
        if shots and len(shots[-1]["walls"]) < len(AFTER_MS):
            after = 1e3 * (self.skin.time_s - shots[-1]["at"])
            if after >= AFTER_MS[len(shots[-1]["walls"])] - 1e-6:
                self._walls()
        return super()._surface_c(at, film)

    def _fire(self, shot):
        before = len(self.shots)
        told = super()._fire(shot)
        if len(self.shots) > before:
            last = self.shots[-1]
            cut = last["pulse"].section
            deep = round(DEEP_MM / (cut.z_mm[1] - cut.z_mm[0]))
            part = np.s_[:, : deep // STEP_Z * STEP_Z, :-1]
            last["ms"] = cut.times_ms.round(3).tolist()
            last["heat"] = warmth(shrink(cut.temperature_c[part]))
            last["cooked"] = np.rint(255 * shrink(cut.omega[part] >= 1)).astype(
                np.uint8
            )
            last["walls"] = warmth(np.nan_to_num(np.array(last["walls"]), nan=LOW_C))
            last["shut"] = self.shut.copy()
            last["burnt"] = np.rint(255 * self.burnt).astype(np.uint8)
            del last["pulse"]
            self._still()
        return told


def shrink(frames):
    """Mean over small blocks of the cut."""
    t, z, x = frames.shape
    x = x // STEP_X * STEP_X
    blocks = frames[:, :, :x].reshape(t, z // STEP_Z, STEP_Z, x // STEP_X, STEP_X)
    return blocks.astype(float).mean((2, 4))


def tissue(case, patch, line):
    """What lies in a cut: 0 epidermis, 1 dermis, 2 fat, 3 blood, 4 wall of a vessel."""
    names = ["epidermis", "dermis", "fat", "blood", "wall"]
    kind = np.array([names.index(t.name) for t in patch.tags], np.uint8)
    (a, y), (b, _) = line
    j = min(int((y + SIZE_MM / 2) / patch.xy), len(patch.y) - 1)
    i = [int(round((v + SIZE_MM / 2) / patch.xy)) for v in (a, b)]
    deep = round(DEEP_MM / patch.dz)
    return kind[patch.labels[:deep:STEP_Z, j, i[0] : i[1] : STEP_X]]


def command(row):
    """The command that a line of the record was made by."""
    shot = Shot(**row["shot"]) if row.get("shot") else None
    return Command(tuple(row["velocity_mm_s"]), shot, row["swap"], row["note"])


def film(record, case, engine=None, **more):
    """Repeat a recorded operation and keep what a replay needs."""
    env = Filmed(case, engine=engine, **more)
    for row in record["trace"]:
        env.step(command(row))
    report = record["summary"]["report"]
    got = env.result(Report(**report) if report else None)
    if got["verdict"] != record["summary"]["verdict"]:
        raise ArithmeticError("It did not go as before")
    return pack(env, got)


def pack(env, result):
    """One file: a head in JSON, then arrays of bytes, all of it deflated."""
    case, patch = env.case, env.skin.patch
    pigment, thick = skin(case, 0.1)
    arrays = dict(
        stills=np.array(env.stills),
        pigment=np.clip(np.rint(pigment * 1000), 0, 255).astype(np.uint8),
        rings=np.rint(env.rings["xyz_mm"] * 1000).astype("<i2"),
        ring_segment=env.rings["segment"].astype("<u2"),
    )
    shots = []
    for k, s in enumerate(env.shots):
        for name in "heat", "cooked", "walls", "shut", "burnt":
            arrays[f"{name}{k}"] = s[name].astype(np.uint8)
        arrays[f"tissue{k}"] = tissue(case, patch, s["line"])
        shots.append(dict(line=s["line"], ms=s["ms"]))
    head = dict(
        format=FORMAT,
        size_mm=SIZE_MM,
        reach_mm=REACH_MM,
        beam_mm=PLAN.beam_mm,
        epidermis_mm=round(float(thick.mean()), 4),
        layers_mm=[layer.thickness_mm for layer in patch.layers],
        cut_mm=[WIDE_MM, DEEP_MM],
        low_c=LOW_C,
        step_c=STEP_C,
        after_ms=AFTER_MS,
        burnt=BURNT,
        chart=case.chart,
        vessels=[dict(mm=v.diameter_mm, points=v.points_mm) for v in patch.vessels],
        segments=[[v, round(a, 3), round(b, 3)] for v, a, b in patch.segments],
        shots=shots,
        result=result,
        trace=env.trace,
        arrays=[],
    )
    data, at = [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        head["arrays"].append([name, a.dtype.str, list(a.shape), at])
        data.append(a.tobytes() + b"\0" * (-a.nbytes % 4))
        at += len(data[-1])
    text = json.dumps(head, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    return zlib.compress(struct.pack("<I", len(text)) + text + b"".join(data), 9)


class Film:
    """A film read back."""

    def __init__(self, data):
        raw = zlib.decompress(data)
        size = struct.unpack("<I", raw[:4])[0]
        self.head = json.loads(raw[4 : 4 + size])
        if self.head["format"] != FORMAT:
            raise ValueError("Not a film of this task")
        self.arrays = {}
        for name, kind, shape, at in self.head["arrays"]:
            count = math.prod(shape)
            values = np.frombuffer(raw, kind, count, 4 + size + at)
            self.arrays[name] = values.reshape(shape)
