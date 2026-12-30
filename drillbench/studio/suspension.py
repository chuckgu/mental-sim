"""Lagged mineral concentration following the conservative volume projection."""

from ..engine import wp
from .cloud import MINERAL, SUSPENDED, ASPIRATED
from .particles import _cell, _id, CAP

EXPONENT = 4.48  # Brzinski & Durian, low-Re non-Brownian uniform spheres


@wp.kernel
def _solid_volume(
    position: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    phase: wp.array(dtype=int),
    origin: wp.vec3,
    h: float,
    ny: int,
    nz: int,
    weight: wp.array(dtype=wp.int64),
    total: wp.array(dtype=wp.int64),
    suspended: wp.array(dtype=wp.int64),
    ids: wp.array(dtype=int),
):
    i = ids[wp.tid()]
    if status[i] < ASPIRATED and phase[i] == MINERAL:
        c = _id(_cell(position[i], origin, h), ny, nz)
        wp.atomic_add(total, c, weight[i])
        if status[i] == SUSPENDED:
            wp.atomic_add(suspended, c, weight[i])


@wp.kernel
def _hinder(
    total: wp.array(dtype=wp.int64),
    scale: float,
    exponent: float,
    gain: wp.array(dtype=float),
):
    i = wp.tid()
    # Saturation is a guard for rejected packing steps. The packing ledger
    # independently rejects any failed allocation or excursion above CAP.
    phi = float(wp.min(total[i], wp.int64(CAP))) * scale
    gain[i] = wp.pow(1.0 - phi, -exponent)


class Concentration:
    """One immutable field during each carrier interval, including all substeps."""

    def __init__(self, p, fill, exponent):
        if not 0.0 <= exponent <= 6.0:
            raise ValueError("Invalid hindered-settling exponent")
        self.exponent = exponent
        self.scale = fill / CAP
        self.phase = wp.array(p.source.phase, dtype=int, device=p.device)
        self.total = wp.zeros_like(p.bed)
        self.suspended = wp.zeros_like(p.bed)
        p.hindrance = wp.ones(self.total.size, dtype=float, device=p.device)

    def update(self, p, weight):
        self.total.zero_()
        self.suspended.zero_()
        f = p.water
        p.roster.sync(p.end)
        wp.launch(
            _solid_volume,
            p.roster.count,
            inputs=[
                p.position,
                p.status,
                self.phase,
                f.origin,
                f.box.pitch,
                *f.box.shape[1:],
                weight,
                self.total,
                self.suspended,
                p.roster.ids,
            ],
            device=p.device,
            record_tape=False,
        )
        wp.launch(
            _hinder,
            self.total.size,
            inputs=[
                self.total,
                self.scale,
                self.exponent,
                p.hindrance,
            ],
            device=p.device,
            record_tape=False,
        )
