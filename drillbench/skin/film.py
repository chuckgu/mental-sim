"""Liquid coolant on the skin, kept as the heat that it can still take up.

The films of `spray.py` last for a fixed time, however much was sprayed. Here a spray
fills the cells of the surface with liquid. It cools the skin until it has boiled away, so
that a short spray is gone sooner than a long one, and sooner from warm skin than from
cold. Away from the middle of the spray less of it arrives.

One set of constants follows published temperatures of plastic, copper and excised human
skin, after sprays of 10 to 500 ms and up to 8 mm from the middle. They, and what stays
open, are in docs/product/research/SKIN_COLD.md. No ice is formed, neither in the film nor
in the skin. Time below zero is only counted.
"""

from dataclasses import dataclass
import math

import numpy as np

from ..engine import wp
from .heat import Boundary

wp.set_module_options({"enable_backward": False})

DRY_J_M2 = 1.0  # less liquid than this counts as none
# Cells of the epidermis that were once colder than this are taken to be dead. In a
# culture of human skin that separates the sprays that did harm, and how deep it went.
FROZEN_C = -20.0
COLDER_C = -15.0, -25.0  # counted as well, to tell how much hangs on that limit
LOOK_S = 0.02  # between two looks whether the film is gone


@dataclass(frozen=True)
class Film:
    """R134a from a straight nozzle of 0.7 to 0.8 mm, 35 to 40 mm above the skin."""

    supply_w_m2: float = 730e3  # in the middle, as heat that the liquid can take up
    full_j_m2: float = 23e3  # of liquid there, when half of what arrives runs off
    whole_j_m2: float = 6.5e3  # with less than this the film has holes
    loss_w_m2: float = 12e3  # to the air
    spray: Boundary = Boundary(13800, -46.5)  # while more arrives
    pool: Boundary = Boundary(30000, -32.4)  # afterwards
    sigma_mm: float = 4.5  # exp(-(r / sigma)**2), and everywhere at least `floor`
    floor: float = 0.035
    reach_mm: float = 11.5  # nothing arrives further out

    def __post_init__(self):
        sizes = (self.supply_w_m2, self.full_j_m2, self.whole_j_m2, self.sigma_mm)
        if not (
            all(0 < v < math.inf for v in (*sizes, self.reach_mm))
            and 0 <= self.loss_w_m2 < math.inf
            and 0 <= self.floor <= 1
            and all(0 < b.h < math.inf for b in (self.spray, self.pool))
        ):
            raise ValueError("Invalid film of coolant")

    def share(self, mm):
        """Of the supply in the middle, this far from it."""
        mm = np.asarray(mm, float)
        bell = np.exp(-((mm / self.sigma_mm) ** 2))
        return np.where(mm <= self.reach_mm, self.floor + (1 - self.floor) * bell, 0.0)


@wp.struct
class Law:
    supply: float
    full: float
    whole: float
    loss: float
    area: float
    zero: float  # the freezing point. Temperatures are relative to the start.
    # Resistance in m2 K/W, and temperature.
    spray: wp.vec2
    pool: wp.vec2
    air: wp.vec2


@wp.kernel
def _soak(
    law: Law,
    dt: float,
    half: wp.array(dtype=float),
    share: wp.array(dtype=float),
    temp: wp.array(dtype=float),
    store: wp.array(dtype=float),
    frost: wp.array(dtype=wp.vec3),
    book: wp.array(dtype=wp.vec2),
    top: wp.array2d(dtype=wp.vec2),
):
    """The boundary of the coming step, and what that step leaves of the liquid.

    The heat step is explicit. It takes exactly the heat that is booked here.
    """
    i = wp.tid()
    t = temp[i]
    m = store[i]
    feed = share[i] * law.supply / (1.0 + m / law.full)
    medium = law.pool
    if share[i] > 0.0:
        medium = law.spray
    g = 1.0 / (half[i] + medium[0])
    # The share of the cell that is covered when the step ends, so that a thin film
    # never gives more than it holds.
    demand = g * wp.max(t - medium[1], 0.0) + law.loss
    wet = wp.min(1.0, (m + dt * feed) / (law.whole + dt * demand))
    taken = wet * g * (t - medium[1])
    lost = wet * law.loss
    left = m + dt * (feed - taken - lost)
    if left < 1.0:  # DRY_J_M2
        lost += left / dt
        left = 0.0
    store[i] = left
    book[i] += law.area * dt * wp.vec2(feed, lost)
    bare = law.area * (1.0 - wet) / (half[i] + law.air[0])
    cold = law.area * wet * g
    top[i, 0] = wp.vec2(bare, -bare * law.air[1])
    top[i, 1] = wp.vec2()
    top[i, 2] = wp.vec2()
    if share[i] > 0.0:
        top[i, 1] = wp.vec2(cold, -cold * medium[1])
    else:
        top[i, 2] = wp.vec2(cold, -cold * medium[1])
    f = frost[i]
    if t < law.zero:
        f[0] += dt
        f[1] = wp.max(f[1], f[0])
        f[2] += dt
    else:
        f[0] = 0.0
    frost[i] = f


class Coolant:
    """The liquid on the surface of one heat grid."""

    def __init__(self, heat, film, air):
        mesh, device = heat.mesh, heat.device
        self.heat, self.film = heat, film
        law = self.law = Law()
        law.supply, law.full = film.supply_w_m2, film.full_j_m2
        law.whole, law.loss = film.whole_j_m2, film.loss_w_m2
        law.area = (mesh.pitch_mm * 1e-3) ** 2
        law.zero = -heat.initial_c
        for name, medium in (("spray", film.spray), ("pool", film.pool), ("air", air)):
            resistance = 1.0 / medium.h if medium.h else 1e12
            setattr(law, name, wp.vec2(resistance, medium.bath_c - heat.initial_c))
        half = (0.5e-3 * mesh.dz_mm[0] / mesh.k[0]).ravel().astype(np.float32)
        self.half = wp.array(half, dtype=float, device=device)
        n = heat.nxy
        self.share = wp.zeros(n, dtype=float, device=device)
        self.store = wp.zeros(n, dtype=float, device=device)
        # Time below zero in s: of this stay, of the longest one, and all together.
        self.frost = wp.zeros(n, dtype=wp.vec3, device=device)
        self.book = wp.zeros(n, dtype=wp.vec2, device=device)  # J brought, J to the air
        self.top = wp.zeros((n, 3), dtype=wp.vec2, device=device)
        self.active = self.spraying = False
        self.course = []  # s, and mm2 of skin under liquid, at every look

    def reset(self):
        for a in (self.share, self.store, self.frost, self.book, self.top):
            a.zero_()
        self.active = self.spraying = False
        self.course = []

    def spread(self, share):
        """Start to spray. `share` is relative to the middle, by surface cell [y, x]."""
        share = np.broadcast_to(share, self.heat.mesh.shape[1:])
        if not (np.isfinite(share).all() and share.min() >= 0):
            raise ValueError("Expected a share of the supply for each surface cell")
        self.share.assign(np.ascontiguousarray(share, np.float32).ravel())
        self.active = self.spraying = True

    def stop(self):
        self.share.zero_()
        self.spraying = False

    def step(self, dt):
        """Before each step of the heat grid."""
        wp.launch(
            _soak,
            dim=self.heat.nxy,
            inputs=[
                self.law,
                dt,
                self.half,
                self.share,
                self.heat.t,
                self.store,
                self.frost,
                self.book,
                self.top,
            ],
            device=self.heat.device,
            record_tape=False,
        )

    def settle(self):
        """Look whether liquid is left, or skin below zero."""
        store = self.store.numpy()
        wet = np.minimum(store / self.film.whole_j_m2, 1.0).sum(dtype=float)
        self.course.append((self.heat.elapsed_s, 1e6 * self.law.area * float(wet)))
        if not self.spraying:
            self.active = bool(store.any() or self.frost.numpy()[:, 0].any())
        return self.active

    def _map(self, values):
        return values.reshape(self.heat.mesh.shape[1:]).astype(float)

    def covered(self):
        """Share of each surface cell [y, x] that liquid covers."""
        return np.minimum(self._map(self.store.numpy()) / self.film.whole_j_m2, 1.0)

    def frost_s(self, total=False):
        """Longest time that each surface cell was below zero without a break, or all
        such times together."""
        return self._map(self.frost.numpy()[:, 2 if total else 1])

    def balance(self):
        """In J. `taken_j` comes from the skin, `left_j` is still liquid."""
        brought, lost = self.book.numpy().sum(axis=0, dtype=float)
        left = self.law.area * float(self.store.numpy().sum(dtype=float))
        taken = float(self.heat.transfer.numpy()[:, 1:].sum(dtype=float))
        defect = brought - lost - left - taken
        return dict(
            brought_j=float(brought),
            lost_j=float(lost),
            left_j=left,
            taken_j=taken,
            relative=abs(defect) / max(brought, 1e-16),
        )
