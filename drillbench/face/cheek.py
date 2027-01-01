"""A cheek with red vessels, made from a seed. Nobody was traced.

x and y run along the skin and z into it, in mm, from the middle of the patch. `Case` is
what is so, and it stays hidden. `chart` is what the robot is told about it.
"""

from dataclasses import dataclass
import math

import numpy as np

from drillbench.skin import Patch, Vessel

SIZE_MM = 16.0
# The vessels stand in two or three nests. One shot covers a nest, and where two of them
# lie close together the shots overlap.
NEST_MM = 2.5  # from its middle to the last of its vessels
MIDDLE_MM = 4.4  # and that from the middle of the patch, across and down
ASUNDER_MM = 6.2  # between two nests, at least
REACH_MM = MIDDLE_MM + NEST_MM
PITCH_MM = 0.02
DEPTH_MM = 0.01  # of a cell
STEP_MM = 0.25  # along a vessel
APART_MM = 0.55  # between vessels that do not belong together
SHADE = 0.04  # between two shades of the skin
# Share of pigment in the epidermis at which the next skin type begins.
TYPES = 0.015, 0.023, 0.036, 0.062, 0.11
ROMAN = "I", "II", "III", "IV", "V", "VI"


@dataclass(frozen=True, slots=True)
class Spot:
    """A mole, or a freckle that is large enough to matter."""

    x_mm: float
    y_mm: float
    radius_mm: float
    pigment: float  # on top of that of the skin


@dataclass(frozen=True, slots=True)
class Case:
    """Hidden from the policy."""

    seed: int = 0
    pigment: float = 0.03  # share of the epidermis that is melanosomes, without sun
    tan: float = 1.0  # times as much since the chart was written
    shade: tuple = (0.0, 0.0, 0.0)  # of a darker side: how much, from where, which way
    spots: tuple = ()
    epidermis_mm: float = 0.07
    basal_ratio: float = 3.0
    nests: tuple = ((-3.0, -3.0), (3.0, 3.0))  # where the vessels stand
    length_mm: float = 24.0  # of them, all together
    blood: float = 0.0131  # of the dermis beside them
    oxygen: float = 0.47  # of that blood, and of the blood in the vessels
    vessel_oxygen: float = 0.85
    output: float = 1.0  # of the laser, as a share of what its display says
    zero_c: float = 0.0  # of the thermometer
    coolant: int | None = None  # so many sprays. Then the canister is empty.
    clot_s: float = 6.0  # a clot stays so long in a vessel that is still open

    @property
    def chart(self):
        """Skin type, from the skin that the sun has not reached."""
        return ROMAN[int(np.searchsorted(TYPES, self.pigment, side="right"))]


def _smooth(random, n, waves):
    """A soft field on n x n points with mean 0 and standard deviation 1."""
    k = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(k, k)
    keep = np.exp(-(np.hypot(kx, ky) ** 2) / waves**2)
    keep[0, 0] = 0.0
    field = np.fft.ifft2(np.fft.fft2(random.standard_normal((n, n))) * keep).real
    return field / field.std()


def along(vessel, mm):
    """The point of its axis so far from its beginning."""
    points = np.array(vessel.points_mm, float)
    way = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.array([np.interp(mm, way, p) for p in points.T])


def nest(random, middle, total_mm, above_mm=0.09):
    """Trunks that come up from below, wind along under the skin and branch.

    `above_mm` of epidermis lie over them at most. None of them reaches into it.
    """
    grown, near, length = [], [], 0.0
    east, south = middle

    def free(x, y, own):
        return all(
            path is own or math.hypot(x - u, y - v) > APART_MM for path, u, v in near
        )

    def wander(x, y, angle, depth, limit, own, rise):
        path, bend, n = [(x, y, depth + rise)], 0.0, 0
        while n * STEP_MM < limit:
            bend = 0.72 * bend + random.normal(0.0, 0.16)
            angle += bend
            for turn in 0.0, 0.5 * math.pi * random.choice((-1, 1)):
                angle += turn
                u = x + STEP_MM * math.cos(angle)
                v = y + STEP_MM * math.sin(angle)
                if math.hypot(u - east, v - south) <= NEST_MM:
                    break
                bend = 0.0
            else:
                break
            if n > 2 and not free(u, v, own):
                break
            x, y, n = u, v, n + 1
            along = n * STEP_MM
            wave = 0.02 * math.sin(1.3 * along + angle)
            path.append((x, y, depth + rise * math.exp(-along / 0.8) + wave))
        return path

    for _ in range(400):
        if length >= total_mm:
            break
        if not grown or random.random() < 0.12:
            own, rise = None, 0.35
            far, angle = 0.8 * NEST_MM * math.sqrt(random.random()), random.uniform(
                0, 2 * math.pi
            )
            x, y = east + far * math.cos(angle), south + far * math.sin(angle)
            wide, angle = random.uniform(0.22, 0.36), random.uniform(0, 2 * math.pi)
            depth, limit = random.uniform(0.27, 0.33), random.uniform(3, 6)
            if not free(x, y, None):
                continue
        else:
            own, wide = grown[random.integers(len(grown))]
            i = min(random.integers(2, max(3, len(own) - 1)), len(own) - 1)
            (x, y, z), before = own[i], own[i - 1]
            angle = math.atan2(y - before[1], x - before[0])
            angle += random.choice((-1, 1)) * random.uniform(0.5, 1.1)
            wide *= random.uniform(0.6, 0.85)
            depth = max(0.19, z - random.uniform(0.0, 0.06))
            rise, limit = z - depth, random.uniform(1.5, 4)
            if wide < 0.10:
                continue
        limit = min(limit, total_mm - length + STEP_MM)
        path = wander(float(x), float(y), angle, depth, limit, own, rise)
        if len(path) < 5:
            continue
        least = above_mm + 0.015 + wide / 2  # to the middle, with the wall
        path = [(u, v, max(z, least)) for u, v, z in path]
        grown.append((path, wide))
        near += [(path, u, v) for u, v, _ in path[2:]]
        length += (len(path) - 1) * STEP_MM
    return tuple(
        Vessel(
            tuple(tuple(round(float(c), 4) for c in p) for p in path), round(wide, 3)
        )
        for path, wide in grown
    )


def places(random, n):
    """Middles of `n` nests that keep their distance."""
    while True:
        at = random.uniform(-MIDDLE_MM, MIDDLE_MM, (n, 2))
        apart = np.hypot(*(at[:, None] - at).transpose(2, 0, 1))[np.triu_indices(n, 1)]
        if (apart >= ASUNDER_MM).all():
            return tuple((round(float(x), 2), round(float(y), 2)) for x, y in at)


def skin(case, pitch_mm=PITCH_MM):
    """Share of pigment and thickness of the epidermis, both on [y, x]."""
    random = np.random.default_rng([case.seed, 2])
    n = round(SIZE_MM / pitch_mm)
    at = (np.arange(n) + 0.5) * pitch_mm - SIZE_MM / 2
    x, y = np.meshgrid(at, at)
    mottle = 0.10 * _smooth(random, n, 4) + 0.05 * _smooth(random, n, 16)
    pigment = case.pigment * case.tan * np.exp(mottle)
    more, edge, turn = case.shade
    across = x * math.cos(turn) + y * math.sin(turn) - edge
    pigment *= 1 + more / (1 + np.exp(-across / 0.5))
    for s in case.spots:
        out = np.hypot(x - s.x_mm, y - s.y_mm) - s.radius_mm
        pigment += s.pigment / (1 + np.exp(out / 0.08))
    thick = case.epidermis_mm * (1 + 0.1 * _smooth(random, n, 6))
    # In steps of 4 %. The engine keeps a material for every shade.
    shades = np.exp(np.round(np.log(pigment) / SHADE) * SHADE)
    return shades, np.clip(thick, 0.05, 0.12)


def patch(case, pitch_mm=PITCH_MM):
    """The cheek as the engine takes it."""
    pigment, thick = skin(case, pitch_mm)
    random = np.random.default_rng([case.seed, 1])
    each, over = case.length_mm / len(case.nests), float(thick.max())
    return Patch(
        size_mm=(SIZE_MM, SIZE_MM),
        vessels=sum((nest(random, at, each, over) for at in case.nests), ()),
        pitch_mm=pitch_mm,
        dz_mm=DEPTH_MM,
        epidermis_mm=thick,
        melanin=pigment,
        basal_ratio=case.basal_ratio,
        dermal_blood=case.blood,
        dermal_so2=case.oxygen,
        vessel_so2=case.vessel_oxygen,
    )


def draw(n, source):
    """`n` patients, spread evenly over every range. `source` is a seed or a generator.

    The ranges and where they come from are in CHEEK.md.
    """
    r = np.random.default_rng(source)

    def spread(low, high, digits):
        part = (r.permutation(n) + r.random(n)) / n
        return [round(float(v), digits) for v in low + (high - low) * part]

    def some(share):
        return r.permutation(n) < round(share * n)

    # Half as dark again as the next, over the whole range.
    pale = [round(math.exp(v), 4) for v in spread(math.log(0.009), math.log(0.025), 6)]
    sun, tan = some(0.4), spread(1.3, 1.8, 2)
    shade, more = some(0.3), spread(0.5, 1.2, 2)
    edge, way = spread(-2.5, 2.5, 2), spread(0.0, 2 * math.pi, 2)
    spot, size, ink = some(0.5), spread(0.6, 1.4, 2), spread(0.08, 0.18, 3)
    x, y = spread(-5.0, 5.0, 2), spread(-5.0, 5.0, 2)
    empty, lasts = some(1 / 3), r.integers(0, 7, n)
    three = some(0.5)
    rest = dict(
        epidermis_mm=spread(0.06, 0.09, 3),
        basal_ratio=spread(2.0, 4.0, 2),
        blood=spread(0.006, 0.018, 4),
        oxygen=spread(0.40, 0.60, 2),
        vessel_oxygen=spread(0.60, 0.95, 2),
        output=spread(0.8, 1.2, 3),
        zero_c=spread(-1.0, 1.0, 2),
    )
    each = spread(8.0, 14.0, 1)
    nests = [places(r, 3 if three[k] else 2) for k in range(n)]
    seeds = r.integers(2**31, size=n)
    rest["clot_s"] = spread(3.0, 9.0, 1)
    return [
        Case(
            seed=int(seeds[k]),
            pigment=pale[k],
            tan=tan[k] if sun[k] else 1.0,
            shade=(more[k], edge[k], way[k]) if shade[k] else (0.0, 0.0, 0.0),
            spots=(Spot(x[k], y[k], size[k], ink[k]),) if spot[k] else (),
            nests=nests[k],
            length_mm=round(each[k] * len(nests[k]), 1),
            coolant=int(lasts[k]) if empty[k] else None,
            **{name: values[k] for name, values in rest.items()},
        )
        for k in range(n)
    ]
