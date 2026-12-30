"""Map /2 contact quadrature to the exposed side of the moving flutes.

An unresolved flute is allowed to carry its load *within* the instrument.
The path from that surface to the bath must be free of other stock. This
geometry uses the mechanical tape alone, with no carrier mesh argument.
"""

from dataclasses import replace
from itertools import product

import numpy as np

from .current import SHAFT
from .lamina import TOP


def opening_ticks(tape):
    """First interval at which each stock cell can pass material."""
    g = tape.trial.world.grid
    when = g.solid.astype(np.int32) * np.iinfo(np.int32).max
    when.flat[tape.cells] = (
        np.searchsorted(tape.ends, np.arange(1, len(tape.cells) + 1)) + 1
    )
    bottom = int(np.flatnonzero(g.solid.any((0, 1)))[0])
    when[:, :, bottom] = np.maximum(when[:, :, bottom], tape.unsealed)
    return when


def outlets(tape, source):
    """Follow the contact meridian to the first open radial discharge.

    A conservative box around the radial segment cannot intersect even one
    unopened mechanical voxel. The basal surface has a separate through gate.
    A blocked shoulder can continue up the shaft. Slip, diameter, phase,
    timing and each quadrature weight are those of the original release.
    """
    g = tape.trial.world.grid
    s = tape.trial.samples
    indices = np.searchsorted(s["time_s"], source.time_s)
    if np.any(indices >= len(s)) or np.any(
        abs(s["time_s"][indices] - source.time_s) > 1e-8
    ):
        raise ValueError("Expected /2 mechanical emission times")
    origin = g.lo - TOP
    when = opening_ticks(tape)
    tip = s["tip_mm"][indices] - TOP
    rel = source.position_mm - tip
    azimuth = np.arctan2(rel[:, 1], rel[:, 0])
    direction = np.column_stack((np.cos(azimuth), np.sin(azimuth)))
    angle = np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1]))
    radius = g.mill.radius
    # The mechanical half diagonal is the uncertainty of a contact centre.
    gap = 0.5 * np.sqrt(3.0) * g.h
    shoulder = np.arccos(SHAFT / radius)
    shoulder_z = radius * np.sin(shoulder)
    arc = np.maximum(0.0, (shoulder - angle) * radius)
    start_z = np.maximum(shoulder_z, rel[:, 2])
    points = np.empty_like(rel)
    which = np.arange(len(tip))
    depth = -np.min(g.axes[2][g.solid.any((0, 1))] - TOP[2]) + g.h * 0.5
    for length in np.arange(0.0, np.pi * radius + depth + 1.0, 0.5 * g.h):
        if not len(which):
            break
        i = which
        lat = np.minimum(shoulder, angle[i] + length / radius)
        on_shaft = length >= arc[i]
        # At the shoulder use the radial normal of the shaft.
        nz = np.where(on_shaft, 0.0, np.sin(lat))
        nr = np.where(on_shaft, 1.0, np.cos(lat))
        height = np.where(on_shaft, start_z[i] + length - arc[i], radius * nz)
        r = np.where(on_shaft, SHAFT, radius * nr)
        base = tip[i] + np.column_stack((direction[i] * r[:, None], height))
        v = base + gap * np.column_stack((direction[i] * nr[:, None], nz))
        lo = np.floor((np.minimum(base, v) - origin) / g.h + 0.5).astype(int)
        hi = np.floor((np.maximum(base, v) - origin) / g.h + 0.5).astype(int)
        # Padded mechanical bounds contain only free space at the edges.
        lo = np.clip(lo, 0, np.array(g.shape) - 1)
        hi = np.clip(hi, 0, np.array(g.shape) - 1)
        available = np.ones(len(i), dtype=bool)
        # The normal offset is less than one cell along each axis.
        for a, b, c in product((lo, hi), repeat=3):
            available &= when[a[:, 0], b[:, 1], c[:, 2]] <= indices[i] + 1
        points[i[available]] = v[available]
        which = i[~available]
    if len(which):
        raise RuntimeError("No exposed flute outlet")
    return replace(source, position_mm=points)
