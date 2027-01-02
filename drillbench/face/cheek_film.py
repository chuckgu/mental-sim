"""The film of an operation on the cheek: everything that a replay shows.

The recorded commands are given once more to the same skin. Every picture that the
policy took has to come out the same, and so has the end. What the film keeps besides:

scenes   how the skin looks at the start, after every shot, whenever new blood has come
         to a vessel, and at the end;
states   what is burnt or frozen, what is closed and what looks so, whenever the referee
         has read it, for a burn can come seconds after the light;
shots    for each shot an upright cut through its beam, with the light in it, and with
         the heat, the burns and the frost from the moment of the light until the next
         shot. Where the light went, how far coolant covers the skin, and for the walls
         of all vessels how hot they are and on which side they are cooked;
sights, heats   what the policy saw.

A cut goes through the injury in its beam, if there is one, and else through the vessels
near the middle, for that is what a replay has to show. It need not be the worst place
under a beam that hurts nobody.
"""

from collections import Counter
import json
import math
import struct
import zlib

import numpy as np

from ..skin.film import FROZEN_C
from .cheek import REACH_MM, SIZE_MM, skin
from .cheek_vessels import BURNT, COLOURS, FROZEN, PLAN, ROUND
from .cheek_vessels import Cheek, Command, Report, Shot, fingerprint

FORMAT = "mental-sim.cheek-film/1"
WIDE_MM, DEEP_MM = 8.0, 1.6  # of the cut
ASIDE_MM = 1.5  # from the middle of the beam to a cut through vessels, at most
LIT_MM = 2.5  # to both sides of the middle, where a vessel in the cut counts
THICK_MM = 0.08  # of blood in the cut. Less is a vessel that is only grazed.
SAME_MM = 1.0  # apart at most are two beams on the same place
REACHES_MM = 5.0  # from the middle of a beam to frost that its coolant may have left
STEP_X, STEP_Z = 2, 1  # cells of the cut that make one of the film
LOW_C, STEP_C = -40.0, 0.75  # of one byte of temperature
WHITE = 320.0  # of a byte for all the light that came
BRIGHT = 50.0  # of a byte for light as strong as what falls on the skin
KINDS = "epidermis", "dermis", "fat", "blood", "wall"
RAYS = 48 << 20  # for every colour of a scene
# The cut is kept so long after the light began, and once more at every time in LATER_S.
EARLY_MS = *range(0, 20, 2), 20, 25, 30, 40, 50, 60, 80, 100


def warmth(values):
    """Temperature in one byte."""
    return np.clip(np.rint((values - LOW_C) / STEP_C), 0, 255).astype(np.uint8)


def part(values):
    """A share in one byte."""
    return np.rint(255 * np.clip(values, 0, 1)).astype(np.uint8)


def shrink(frames):
    """Mean over small blocks of a cut, the last two axes."""
    deep, long = frames.shape[-2] // STEP_Z, frames.shape[-1] // STEP_X
    kept = frames[..., : deep * STEP_Z, : long * STEP_X].astype(float)
    return kept.reshape(*frames.shape[:-2], deep, STEP_Z, long, STEP_X).mean((-3, -1))


def row(patch, line):
    """Where a cut lies among the cells: its row, and from where to where in it."""
    (a, y), (b, _) = line
    j = min(int((y + SIZE_MM / 2) / patch.xy), len(patch.y) - 1)
    return j, *(int(round((v + SIZE_MM / 2) / patch.xy)) for v in (a, b))


def span(x):
    """From where to where a cut goes whose beam lands at `x`."""
    half, edge = WIDE_MM / 2, SIZE_MM / 2 - 1e-6
    x = min(max(x, half - edge), edge - half)
    return x - half, x + half


def height(patch, at, hurt=(), always=()):
    """On which height to cut through a beam that lands there, and what the cut shows:
    an injury in the beam, or one that it has to show `always`, where most of it lies in
    one line. Else the vessels. Of an injury also the square millimetres in the cut."""
    (a, b), beam = span(at[0]), PLAN.beam_mm / 2
    hurt = [h for h in hurt if a - 0.01 < h[0] - 0.5 and h[0] + 0.5 < b + 0.01]
    due = {h[1] for h in hurt if h in always or math.dist(h, at) < beam}
    if due:
        lines = Counter(y for _, y in hurt if y in due)
        line = min(lines, key=lambda y: (-lines[y], abs(y - at[1]), y))
        return line, "injury", sorted(x for x, y in hurt if y == line)
    cells = [(v + SIZE_MM / 2) / patch.xy for v in at]
    (a, b), (c, d) = (
        (max(round(v - far / patch.xy), 0), round(v + far / patch.xy) + 1)
        for v, far in zip(cells, (LIT_MM, ASIDE_MM))
    )
    blood = kinds(patch)[patch.labels[: round(DEEP_MM / patch.dz), c:d, a:b]]
    blood = (blood == KINDS.index("blood")).sum(axis=0) >= THICK_MM / patch.dz
    # How often a line comes from other tissue into a vessel.
    often = (np.diff(blood.astype(int), axis=1, prepend=0) > 0).sum(axis=1)
    apart = np.abs(np.arange(c, c + len(often)) + 0.5 - cells[1])
    best = np.lexsort((apart, -often))[0]
    if not often[best]:
        return at[1], "middle", []
    return float((c + best + 0.5) * patch.xy - SIZE_MM / 2), "vessels", []


class Cuts:
    """Where the film of an operation cuts through its places.

    Coolant reaches farther than light. Where that of two places meets, skin can freeze
    that lies in no beam. So the worst injury of every policy is shown at the place that
    is nearest to it, even from outside the beam."""

    def __init__(self, patch, places=(), hurt=()):
        """`places` are where the shots land, and `hurt` is for every policy the square
        millimetres that it injured, the worst one first."""
        self.patch, self.made = patch, []
        self.hurt = list(dict.fromkeys(tuple(h) for each in hurt for h in each))
        self.worst = []
        for worst in {tuple(each[0]) for each in hurt if each}:
            near = min(places, key=lambda at: math.dist(at, worst), default=None)
            if near and math.dist(near, worst) < REACHES_MM:
                self.worst.append((near, worst))

    def at(self, middle):
        """Another shot on the same place is shown in the same cut."""
        for there, found in self.made:
            if math.dist(there, middle) < SAME_MM:
                return found
        always = [h for near, h in self.worst if math.dist(near, middle) < SAME_MM]
        self.made.append((middle, height(self.patch, middle, self.hurt, always)))
        return self.made[-1][1]


def kinds(patch):
    """For every label of the patch, which of `KINDS` it is."""
    return np.array([KINDS.index(t.name) for t in patch.tags], np.uint8)


def went(light, skin):
    """Into what the light of a shot went, as shares of all that fell on the skin."""
    patch, counts, told = skin.patch, skin.counts, light.fractions()
    rows = light.dose_j.sum(axis=(1, 2))
    above = sum(layer.thickness_mm for layer in patch.layers[:-1])
    under = np.cumsum(counts) * patch.dz - above
    fat = rows @ np.clip(under / (counts * patch.dz), 0, 1)
    epidermis, vessels = light.epidermis_j.sum(), light.vessel_j.sum()
    shares = dict(
        reflected=told["total_reflection"] * light.incident_j,
        epidermis=epidermis,
        dermis=rows.sum() - epidermis - vessels - fat,
        vessels=vessels,
        fat=fat,
        deeper=(told["transmitted"] + told["side"]) * light.incident_j
        + light.deep_absorbed_j,
    )
    fell = light.incident_j - light.outside_j
    return {k: round(float(v / fell), 4) for k, v in shares.items()}


def glow(light, skin, line, j_cm2):
    """How strong the light was in a cut, as a multiple of what fell on the skin: what
    the cells there took up, over what they take up of light that strong.

    The engine counts on coarse cells, and on fine ones in a box around all vessels. So
    the cut is as thick as one coarse cell."""
    patch, grid, n, counts = skin.patch, skin.grid, skin.factor, skin.counts
    j, a, b = row(patch, line)
    j, shape = j // n, patch.labels.shape
    absorbs = grid.coeff.numpy()[:, 0] * 10 / grid.scale  # per cm
    labels = grid.labels.reshape(shape)[:, j * n : (j + 1) * n].numpy()
    takes = absorbs[labels].sum(axis=1) * patch.xy**2 * patch.dz / 1e3  # cm2
    down, over = np.r_[0, np.cumsum(counts)[:-1]], np.arange(0, shape[2], n)
    whole = np.add.reduceat(np.add.reduceat(takes, down, axis=0), over, axis=1)
    each = np.repeat(np.repeat(light.dose_j[:, j] / whole, counts, axis=0), n, axis=1)
    took = each * takes
    if skin.nest:
        (x, y, z), (wide, long, deep) = skin.nest.window
        if y <= j * n < y + long:
            fine = light.resolved.reshape((deep, long, wide))
            fine = fine[:, j * n - y : (j + 1) * n - y].numpy().sum(axis=1)
            took[z : z + deep, x : x + wide] = fine * light.quantum_j
    at = np.s_[: round(DEEP_MM / patch.dz), a:b]
    return shrink(took[at]) / shrink(takes[at]) / j_cm2


class Filmed(Cheek):
    """The same operation under a second camera."""

    def __init__(self, case, places=(), hurt=(), **more):
        self.scenes, self.states, self.shots = [], [], []
        self.began_s, self.sprays_s = 0.0, []  # of the shot that is being given
        super().__init__(case, **more)
        self.cuts = Cuts(self.skin.patch, places, hurt)
        rings = self.skin.damage()["wall"].samples
        self.rings = dict(segment=rings.segment, xyz_mm=rings.xyz_mm[:, ::2])
        self._scene()

    def _scene(self):
        seed = 11 + len(self.scenes)
        photo = self.skin.picture(COLOURS, rays=RAYS, seed=seed)
        width = round(0.1 / photo.pixel_mm[0])
        seen = np.moveaxis(photo.integrated(width).diffuse, 0, -1)
        self.scenes.append(dict(at_s=self.skin.time_s, picture=light(seen)))

    def _state(self):
        # No new blood is due where it has come already.
        pale = self.shut | np.isfinite(self.fresh_s)
        self.states.append(
            dict(
                at_s=self.skin.time_s,
                around=part(self.around),
                pale=pale.astype(np.uint8),
                burnt=part(self.burnt),
                frozen=part(self.frozen),
            )
        )

    def _look(self):
        super()._look()
        self._state()

    def _refill(self, pieces):
        super()._refill(pieces)
        self._state()
        self._scene()

    def _keep(self, ms, heat, cooked, coldest):
        """Add cuts to the last shot."""
        last = self.shots[-1]
        deep = round(DEEP_MM / self.skin.patch.dz)
        last["ms"] += [round(float(v), 1) for v in np.atleast_1d(ms)]
        last["heat"].append(warmth(shrink(heat[..., :deep, :-1])))
        last["cooked"].append(part(shrink(cooked[..., :deep, :-1] >= 1)))
        last["frozen"].append(part(shrink(coldest[..., :deep, :-1] <= FROZEN_C)))

    def _walls(self, ms):
        last = self.shots[-1]
        rings = self.skin.damage()["wall"].samples
        last["walls_ms"].append(ms)
        last["walls"].append(warmth(np.nan_to_num(rings.temperature_c[:, ::2], nan=33)))
        # One bit for every direction. The first is the side of the surface.
        cooked = np.nan_to_num(rings.omega) >= 1
        last["cooked_walls"].append(cooked @ (1 << np.arange(cooked.shape[1])))

    def _light(self, beam, pulse_ms):
        y, through, injured = self.cuts.at(beam.center_mm)
        line = tuple((x, y) for x in span(beam.center_mm[0]))
        pulse = self.skin.fire(beam, pulse_ms, section=line)
        self.shots.append(dict(line=line, through=through, injured_mm=injured))
        self.shots[-1]["lit_s"] = pulse.start_s
        self.shots[-1] |= dict(began_s=self.began_s, sprays_s=self.sprays_s)
        self.shots[-1] |= dict(ms=[], heat=[], cooked=[], frozen=[])
        self.shots[-1] |= dict(walls_ms=[], walls=[], cooked_walls=[])
        lit = glow(pulse.light, self.skin, line, beam.fluence_j_cm2)
        self.shots[-1] |= dict(where=went(pulse.light, self.skin), light=lit)
        self.pulse = pulse
        self._walls(pulse_ms)

    def _cool(self, ms, at):
        start = self.skin.time_s
        super()._cool(ms, at)
        self.sprays_s.append([round(start, 4), round(self.skin.time_s, 4)])

    def _fire(self, shot):
        before = len(self.shots)
        self._live()
        self.began_s, self.sprays_s = self.skin.time_s, []
        told = super()._fire(shot)
        if len(self.shots) > before:
            cut = self.pulse.section
            at = [int(abs(cut.times_ms - ms).argmin()) for ms in EARLY_MS]
            self._keep(
                cut.times_ms[at],
                cut.temperature_c[at],
                cut.omega[at],
                cut.coldest_c[at],
            )
            self.pulse = None
            self._later()
            self._scene()
        return told

    def wet(self, k):
        """How far coolant lay around the middle of a shot: ms from the start of its
        light, and mm."""
        mine, later = self.shots[k], self.shots[k + 1 : k + 2]
        end_s = later[0]["began_s"] if later else math.inf
        return [
            [round(1e3 * (s - mine["lit_s"]), 1), round(math.sqrt(mm2 / math.pi), 2)]
            for s, mm2 in self.skin.coolant.course
            if mine["began_s"] < s <= end_s
        ]

    def _later(self):
        """Between two shots the skin cools, and that is kept as well."""
        last = self.shots[-1]
        cut, ms = self.skin.cut(last["line"]), 1e3 * (self.skin.time_s - last["lit_s"])
        self._keep(
            ms, *(v[None] for v in (cut.temperature_c, cut.omega, cut.coldest_c))
        )
        self._walls(round(ms, 1))


def tissue(patch, line):
    """What lies in a cut: 0 epidermis, 1 dermis, 2 fat, 3 blood, 4 wall of a vessel."""
    (j, a, b), deep = row(patch, line), round(DEEP_MM / patch.dz)
    return kinds(patch)[patch.labels[:deep:STEP_Z, j, a:b:STEP_X]]


def as_read(value):
    """What comes back from a file."""
    return json.loads(json.dumps(value))


def command(row):
    """The command that a line of the record was made by."""
    shot = Shot(**row["shot"]) if row.get("shot") else None
    return Command(tuple(row["velocity_mm_s"]), shot, row["swap"], row["note"])


def film(record, case, engine=None, hurt=(), **more):
    """Repeat a recorded operation and keep what a replay needs. The cuts go through its
    injuries, and through those that other policies left in this patient, if told: for
    each of them the `hurt_mm` of its summary."""
    places = [row["at_mm"] for row in record["trace"] if row.get("given_j_cm2")]
    hurt = [record["summary"]["hurt_mm"], *hurt]
    env = Filmed(case, places, hurt, engine=engine, **more)
    album, seen = list(record["seen"]), dict(image=[], heat=[])
    for row in [*record["trace"], None]:
        o = env.observe()
        while album and album[0][0] == o.time_s:
            time_s, name, print_ = album.pop(0)
            shown = getattr(o, name)
            if fingerprint(shown) != print_:
                raise ArithmeticError(f"Another {name} than before at {time_s} s")
            seen[name].append((time_s, shown))
        if row:
            env.step(command(row))
    report = record["summary"]["report"]
    got = env.result(Report(**report) if report else None)
    env._scene()
    if as_read(got) != as_read(record["summary"]):
        raise ArithmeticError(f"It did not end as before: {got}")
    if as_read(env.trace) != as_read(record["trace"]):
        raise ArithmeticError("On the way something was not as before")
    return pack(env, got, seen)


def light(seen):
    """Reflectance in one byte."""
    return np.clip(np.rint(seen * WHITE), 0, 255).astype(np.uint8)


def pack(env, result, seen):
    """One file: a head in JSON, then arrays of bytes, all of it deflated."""
    case, patch = env.case, env.skin.patch
    pigment, thick = skin(case, 0.1)
    arrays = dict(
        pictures=np.array([s["picture"] for s in env.scenes]),
        around=np.array([s["around"] for s in env.states]),
        pale=np.array([s["pale"] for s in env.states]),
        burnt=np.array([s["burnt"] for s in env.states]),
        frozen=np.array([s["frozen"] for s in env.states]),
        sights=np.array([light(v) for _, v in seen["image"]]),
        heats=np.array([warmth(v) for _, v in seen["heat"]]),
        pigment=np.clip(np.rint(pigment * 1000), 0, 255).astype(np.uint8),
        rings=np.rint(env.rings["xyz_mm"] * 1000).astype("<i2"),
        ring_segment=env.rings["segment"].astype("<u2"),
    )
    shots = []
    for k, s in enumerate(env.shots):
        arrays[f"tissue{k}"] = tissue(patch, s["line"])
        arrays[f"light{k}"] = np.clip(np.rint(s["light"] * BRIGHT), 0, 255).astype("u1")
        for name in "heat", "cooked", "frozen":
            arrays[f"{name}{k}"] = np.concatenate(
                [a.reshape(-1, *a.shape[-2:]) for a in s[name]]
            )
        arrays[f"walls{k}"] = np.array(s["walls"])
        arrays[f"cooked_walls{k}"] = np.array(s["cooked_walls"]).astype("<u2")
        kept = "line", "through", "injured_mm", "lit_s", "sprays_s", "where"
        kept += "ms", "walls_ms"
        shots.append({name: s[name] for name in kept} | dict(wet=env.wet(k)))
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
        white=WHITE,
        light_step=BRIGHT,
        burnt=BURNT,
        frozen=FROZEN,
        round=ROUND,
        chart=case.chart,
        vessels=[dict(mm=v.diameter_mm, points=v.points_mm) for v in patch.vessels],
        segments=[[v, round(a, 3), round(b, 3)] for v, a, b in patch.segments],
        scenes_s=[round(s["at_s"], 3) for s in env.scenes],
        states_s=[round(s["at_s"], 3) for s in env.states],
        sights_s=[t for t, _ in seen["image"]],
        heats_s=[t for t, _ in seen["heat"]],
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
