"""The film of coolant of `drillbench/skin/film.py` against published measurements.

One column for each place, with the solid that was measured on. The constants of the film
were fitted to the first four studies. The fifth was left out: another nozzle on another
solid, started from 20 and from 70 C. Values read from a figure are marked `figure`.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from drillbench.skin.film import FROZEN_C, Coolant, Film
from drillbench.skin.heat import Boundary, Heat, Mesh

AIR = Boundary(10, 21)
# Kao 2004, table 1 and figure 8. A plastic block with 20 um of aluminium on it, at 20 C.
# For a spray of so many ms: s below zero, and s until the film is gone (figure).
PLASTIC = {
    10: (0.058, 0.03),
    20: (0.210, 0.10),
    40: (0.965, 0.45),
    80: (1.850, 0.95),
    100: (2.300, 1.15),
    200: (5.200, 2.15),
    500: (10.500, None),
}
# Majaron 2002. About 100 ms on a disc of copper, 0.42 mm thick: kJ/m2 taken from it.
COPPER = 55.0, 62.0
# Franco 2005, figure 6a. 60 ms on plastic with aluminium at 22.5 C: C, so many ms after
# the start (rows) and so many mm from the middle (columns), mean of both sides.
RING_MM = 0, 2, 4, 5, 6, 7, 8
RINGS = {
    30: (-36, -33.7, -16, 3.8, 11, 15.8, 16.3),
    60: (-33, -33, -29.5, -19, -4, 5, 9.3),
    90: (-32, None, -31, -27, -12, 0.3, 5.5),
    120: (-31.5, None, -31, -28, -17, -2, 4.8),
}
MEAN_S = 0.015  # over which they averaged
# Zhang 2006, figures 4 to 6. Excised human skin from 30.5 C. Four pulses of a 1,450 nm
# laser with coolant between them, and a last spray of 10 ms. C at 50 and 100 um, for s
# from the start of the record, after the last pulse only.
ZHANG = (
    (0.005, 0.005, 50, {0.315: 6, 0.35: 9, 0.4: 13.5, 0.5: 17, 0.6: 20.5, 1.0: 25.5}),
    (0.005, 0.005, 100, {0.35: 21, 0.42: 17.5, 0.5: 18.5, 0.6: 20, 1.0: 23.7}),
    (0.010, 0.006, 50, {0.34: 9, 0.385: 1.5, 0.42: 4.5, 0.5: 6, 0.6: 9, 1.0: 18}),
    (0.010, 0.006, 100, {0.35: 18, 0.42: 12, 0.5: 13.5, 0.6: 15.5, 1.0: 21.5}),
)
LIGHT_J_M2, LIGHT_M = 1e4, 700.0  # taken up by that skin, and how it falls with depth
# Kao 2004. Human cells grown to 50 um of epidermis on collagen. Share of it that was dead
# seven days after one spray: nothing, "the upper half", "the entire epidermis". How warm
# the culture was when it was sprayed is not said.
CULTURE_MM = 0.05
DEAD = {40: 0.0, 80: 0.0, 100: 0.5, 200: 0.5, 500: 1.0}
# Ramirez-San-Juan 2004, figures 3 to 5. Epoxy with 90 um of silver on it. For a spray of
# so many ms: lowest C and s below zero, from 20 C and from 70 C.
EPOXY = {
    40: ((-38.7, 1.63), (-18.5, 0.38)),
    50: ((-40.3, 1.88), (-20.8, 0.47)),
    70: ((-41.5, 2.53), (-22.2, 0.64)),
    80: ((-42.4, 2.78), (-24.3, 0.70)),
    110: ((-44.4, 2.99), (-27.0, 0.97)),
}


class Column:
    """A solid under the film. A metal sheet on it only adds heat capacity."""

    def __init__(
        self,
        k,
        c,
        initial_c,
        *,
        sheet=0.0,
        film=Film(),
        dz_mm=None,
        flow=None,
        air=AIR,
    ):
        if dz_mm is None:
            dz_mm = [0.01]
            while sum(dz_mm) < 12:
                dz_mm.append(min(dz_mm[-1] * 1.08, 1.0))
        dz = np.array(dz_mm, float)
        self.z = np.cumsum(dz) - dz / 2
        k, c = (
            np.broadcast_to(v(self.z) if callable(v) else v, dz.shape) for v in (k, c)
        )
        c = np.array(c, float)
        c[0] += sheet / (dz[0] * 1e-3)
        shape = (len(dz), 1, 1)
        self.k0 = float(k[0])
        if flow is not None:
            flow = np.array(flow(self.z), np.float32).reshape(shape)
        self.mesh = Mesh(
            *(np.array(v, np.float32).reshape(shape) for v in (k, c)),
            *(1.0, dz, None, flow),
        )
        self.heat = Heat(self.mesh, initial_c=initial_c, device="cpu")
        self.film = Coolant(self.heat, film, air)
        self.sheet, self.rows = sheet, [(0.0, initial_c, initial_c, 0.0)]

    def go(self, seconds, watch=None, heat_w=None):
        """Advance, and keep the temperature of the face about every 2 ms."""
        n = max(1, round(seconds / 0.002))
        for _ in range(n):
            self.heat.advance(seconds / n, film=self.film, light=heat_w, fraction=1 / n)
            t = self.heat.temperatures().ravel()
            b = self.film.top.numpy()[0].sum(axis=0)
            flux = (b[0] * (t[0] - self.heat.initial_c) + b[1]) / 1e-6
            face = (
                t[0]
                if self.sheet
                else t[0] - flux * self.mesh.dz_mm[0] * 5e-4 / self.k0
            )
            at = t[0] if watch is None else np.interp(watch * 1e-3, self.z, t)
            left = float(self.film.store.numpy()[0])
            self.rows.append((self.heat.elapsed_s, float(face), float(at), left))

    def spray(self, ms, share=1.0, watch=None):
        self.film.spread(share)
        self.go(ms * 1e-3, watch)
        self.film.stop()

    def read(self):
        """Time, face, the depth that is watched, and the share that liquid covers."""
        t, face, at, left = np.array(self.rows).T
        return t, face, at, np.minimum(left / self.film.film.whole_j_m2, 1.0)

    def taken(self):
        """From the solid, kJ/m2."""
        return self.film.balance()["taken_j"] / 1e-6 / 1e3

    def gone(self):
        """When the film is gone: less than a twentieth of the surface is covered."""
        t, _, _, wet = self.read()
        return float(t[wet > 0.05].max(initial=0.0))

    def below(self):
        t, face, _, _ = self.read()
        return float(np.sum(np.diff(t) * (face[1:] < 0)))


def plastic(initial_c, film):
    return Column(0.19, 1190 * 1470.0, initial_c, sheet=20e-6 * 2710 * 896, film=film)


def skin(epidermis_mm, initial_c, film, dz_mm=None, **more):
    def k(z):
        return np.where(z < epidermis_mm, 0.26, 0.53)

    return Column(k, 4.32e6, initial_c, film=film, dz_mm=dz_mm, **more)


def fine(depth_mm=6.0):
    """Layers of 5 um down to 0.1 mm, and thicker ones below."""
    dz_mm = [0.005] * 20
    while sum(dz_mm) < depth_mm:
        dz_mm.append(min(dz_mm[-1] * 1.12, 0.5))
    return dz_mm


def coldest(column, epidermis_mm):
    """Share of the epidermis that was once colder than FROZEN_C, and the lowest
    temperature half way through it."""
    lowest = column.heat.initial_c + column.heat.history.numpy()[:, 1]
    reach = np.interp(FROZEN_C, lowest, column.z) if lowest[0] < FROZEN_C else 0.0
    half = float(np.interp(epidermis_mm / 2, column.z, lowest))
    return min(reach / epidermis_mm, 1.0), half


def frozen(epidermis_mm, initial_c, ms, film):
    """What one spray does to it."""
    assert epidermis_mm <= 0.1
    c = skin(epidermis_mm, initial_c, film, fine())
    c.spray(ms)
    c.go(0.15)
    return coldest(c, epidermis_mm)


class Lit:
    """Light that is taken up with depth, for `Heat.advance`."""

    def __init__(self, mesh, j_m2, per_m):
        import warp as wp

        edges = np.r_[0.0, np.cumsum(mesh.dz_mm)] * 1e-3
        part = np.exp(-per_m * edges[:-1]) - np.exp(-per_m * edges[1:])
        self.quantum_j = j_m2 * 1e-6 / 2**40
        quanta = np.rint(part * 2**40).astype(np.int64)
        self.quanta = wp.array(quanta, dtype=wp.int64, device="cpu")
        self.shape = mesh.shape
        self.absorbed_j = float(quanta.sum()) * self.quantum_j


def run(film=Film()):
    out = dict(plastic=[], rings=[], skin_after_laser=[], epoxy=[], skin=[])
    for ms, (below, gone) in PLASTIC.items():
        c = plastic(20.0, film)
        c.spray(ms)
        c.go(1.4 * below)
        out["plastic"].append(
            dict(
                spray_ms=ms,
                below_zero_s=round(c.below(), 3),
                measured_below_zero_s=below,
                film_gone_s=round(c.gone(), 3),
                figure_film_gone_s=gone,
                taken_kj_m2=round(c.taken(), 1),
            )
        )
    disc = Column(390.0, 8920 * 390.0, 22.0, film=film, dz_mm=[0.105] * 4)
    disc.spray(100)
    disc.go(0.5)
    out["copper"] = dict(taken_kj_m2=round(disc.taken(), 1), measured_kj_m2=COPPER)
    for k, mm in enumerate(RING_MM):
        c = plastic(22.5, film)
        c.spray(60, float(film.share(mm)))
        c.go(0.08)
        t, face, _, _ = c.read()
        fine = np.arange(-MEAN_S, 0.14, 5e-4)
        smooth = np.interp(fine, t, face)
        for ms, seen in RINGS.items():
            if seen[k] is not None:
                near = abs(fine - ms * 1e-3) <= MEAN_S / 2
                out["rings"].append(
                    dict(
                        from_middle_mm=mm,
                        after_ms=ms,
                        c=round(float(smooth[near].mean()), 1),
                        figure_c=seen[k],
                    )
                )
    for first, between, um, seen in ZHANG:
        c = skin(um * 1e-3, 30.5, film)
        light = Lit(c.mesh, LIGHT_J_M2 / 4, LIGHT_M)
        c.go(0.02, um)
        c.spray(1e3 * first, watch=um)
        c.go(0.005, um)
        for k in range(4):
            n = 20
            for _ in range(n):
                c.heat.advance(0.0525 / n, film=c.film, light=light, fraction=1 / n)
            c.go(1e-6, um)
            c.spray(1e3 * (between if k < 3 else 0.010), watch=um)
            c.go(0.005, um)
        c.go(1.0 - c.heat.elapsed_s, um)
        t, _, at, _ = c.read()
        for s, v in seen.items():
            out["skin_after_laser"].append(
                dict(
                    depth_um=um,
                    first_spray_ms=1e3 * first,
                    at_s=s,
                    c=round(float(np.interp(s, t, at)), 1),
                    figure_c=v,
                )
            )
    for ms, both in EPOXY.items():
        for start, (low, below) in zip((20.0, 70.0), both):
            c = Column(0.17, 1150 * 1500.0, start, sheet=90e-6 * 10490 * 235, film=film)
            c.spray(ms)
            c.go(1.7 * below)
            out["epoxy"].append(
                dict(
                    spray_ms=ms,
                    from_c=start,
                    lowest_c=round(float(c.read()[1].min()), 1),
                    figure_lowest_c=low,
                    below_zero_s=round(c.below(), 2),
                    figure_below_zero_s=below,
                )
            )
    for ms in (10, 20, 30, 40, 50, 80, 100, 200):
        c = skin(0.07, 33.0, film)
        c.spray(ms, watch=70)
        c.go(1.5, 70)
        t, face, at, _ = c.read()
        out["skin"].append(
            dict(
                spray_ms=ms,
                taken_kj_m2=round(c.taken(), 1),
                film_gone_s=round(c.gone(), 3),
                below_zero_s=round(c.below(), 3),
                longest_below_zero_s=round(float(c.film.frost_s()[0, 0]), 3),
                lowest_c=round(float(face.min()), 1),
                at_70_um_after_20_ms_c=round(
                    float(np.interp(ms / 1e3 + 0.02, t, at)), 1
                ),
            )
        )
    return out


def injuries(film=Film()):
    """What the cold kills, in the culture that was looked at and in the skin of a face."""
    culture = [
        dict(
            spray_ms=ms,
            dead=seen,
            from_c=start,
            frozen=round(frozen(CULTURE_MM, start, ms, film)[0], 2),
            half_way_c=round(frozen(CULTURE_MM, start, ms, film)[1], 1),
        )
        for start in (20.0, 25.0, 33.0, 37.0)
        for ms, seen in DEAD.items()
    ]
    face = [
        dict(
            epidermis_um=um,
            from_c=start,
            spray_ms=ms,
            frozen=round(frozen(um / 1e3, start, ms, film)[0], 2),
        )
        for um in (60, 75, 90)
        for start in (33.0, 25.0, 20.0, 15.0, 10.0, 5.0)
        for ms in (30, 50, 80, 100, 200)
    ]
    return dict(frozen_c=FROZEN_C, culture=culture, face=face)


def misses(out):
    """How far the calculation is off, root mean square."""

    def rms(rows, a, b, log=False):
        pairs = [(r[a], r[b]) for r in rows if r[b] is not None]
        off = [np.log(x / y) if log else x - y for x, y in pairs]
        v = float(np.sqrt(np.mean(np.square(off))))
        return round(100 * (np.exp(v) - 1)) if log else round(v, 1)

    return dict(
        plastic_below_zero_percent=rms(
            out["plastic"], "below_zero_s", "measured_below_zero_s", log=True
        ),
        plastic_film_gone_percent=rms(
            out["plastic"], "film_gone_s", "figure_film_gone_s", log=True
        ),
        rings_c=rms(out["rings"], "c", "figure_c"),
        skin_after_laser_c=rms(out["skin_after_laser"], "c", "figure_c"),
        epoxy_below_zero_percent=rms(
            [r for r in out["epoxy"] if r["from_c"] == 20],
            "below_zero_s",
            "figure_below_zero_s",
            log=True,
        ),
        epoxy_lowest_c=rms(out["epoxy"], "lowest_c", "figure_lowest_c"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    found = run()
    found = dict(misses=misses(found), **found, injuries=injuries())
    text = json.dumps(found, indent=1, allow_nan=False)
    if a.output:
        a.output.write_text(text + "\n")
    else:
        print(text)
