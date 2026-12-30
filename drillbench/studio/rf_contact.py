"""Electrical and hydraulic contact mapped to the same material inventory.

A collar is a prescribed deformed boundary. Its lobes have the temperature
of the closest ligament parcel. They carry no independent heat capacity.
"""

from dataclasses import dataclass, replace
from math import prod as mathprod
import operator

import numpy as np
from scipy.ndimage import distance_transform_edt

from .rf_domain import LocalGrid, Tip, layout
from .thermometry import Tissue


def _nearest(mask):
    if not mask.any():
        raise ValueError("No parcel of the requested material in the local domain")
    index = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return np.ravel_multi_index(tuple(index), mask.shape).astype(np.int32)


def _global(local, region, shape, flat):
    coords = np.unravel_index(flat, local)
    return np.ravel_multi_index(
        tuple(x + s.start for x, s in zip(coords, region, strict=True)), shape
    ).astype(np.int32)


@dataclass(frozen=True, slots=True)
class ContactMap:
    fixture: object
    centre: tuple
    tip: Tip
    grid: LocalGrid
    tool: np.ndarray
    blocked: np.ndarray
    owner: np.ndarray
    members: np.ndarray
    max_copies: int

    @classmethod
    def at(cls, fixture, centre, tip):
        if len(centre) != 3 or not np.isfinite(centre).all():
            raise ValueError("Invalid electrode centre")
        grid = LocalGrid.at(fixture, centre)
        total = fixture.labels.shape
        g = layout(grid.material, grid.axes, tip)
        tool = np.zeros(total, bool)
        collar = np.zeros_like(tool)
        tool[grid.region] = g.tool
        collar[grid.region] = g.wrapped
        members = np.flatnonzero(collar).astype(np.int32)
        owner = np.empty_like(members)
        maximum = 0
        if members.size:
            closest = _nearest(grid.material == Tissue.LIGAMENT)
            owner = _global(grid.material.shape, grid.region, total, closest[g.wrapped])
            order = np.argsort(owner, kind="stable")
            owner, members = owner[order], members[order]
            maximum = int(np.unique(owner, return_counts=True)[1].max())
        if np.any(collar[:, :, : fixture.pad]):
            raise ValueError("Closure below the hydraulic grid")
        return cls(
            fixture,
            tuple(centre),
            tip,
            grid,
            tool[:, :, fixture.pad :],
            collar[:, :, fixture.pad :],
            owner,
            members,
            maximum,
        )


class Projection:
    """Pull back temperature and push forward Joule power with transpose maps.

    Metal, collars and saline are rasterized on the electrical grid. A fine
    fluid sample inside a blocked parent transfers to the nearest wet parent.
    Other disconnected hydraulic voids remain electrically insulating.
    """

    def __init__(self, patch, wet, factor):
        f = patch.fixture
        wet = np.asarray(wet)
        if (
            wet.shape != f.box.shape
            or wet.dtype != bool
            or np.any(
                wet & (patch.blocked | patch.tool | (f.labels[:, :, f.pad :] != 0))
            )
        ):
            raise ValueError("Electrical contact overlaps the hydraulic mask")
        self.patch = patch
        self.grid = q = LocalGrid.at(f, patch.centre, factor=operator.index(factor))
        self.pitch_mm = q.pitch_mm
        region = q.region
        parent = patch.grid.material
        g = layout(q.material, q.axes, patch.tip)

        def local(array):
            # The patch can extend below the lower fluid boundary.
            part = np.zeros(parent.shape, bool)
            s = region[-1]
            begin = max(f.pad, s.start)
            if s.stop > begin:
                part[:, :, begin - s.start :] = array[
                    region[:2] + (slice(begin - f.pad, s.stop - f.pad),)
                ]
            return part

        valid = local(wet)
        if not valid.any():
            raise ValueError("No fluid near bipolar contact")
        parent_id = np.arange(parent.size, dtype=np.int32).reshape(parent.shape)
        for axis in range(3):
            if factor > 1:
                parent_id = parent_id.repeat(factor, axis)
        movable = valid | local(patch.blocked) | local(patch.tool)
        g = replace(g, wet=g.wet & movable.ravel()[parent_id])
        self.geometry = g
        owners = parent_id.copy()
        if g.wrapped.any():
            nearest = _nearest(parent == Tissue.LIGAMENT)
            owners[g.wrapped] = nearest.ravel()[parent_id[g.wrapped]]
        fringe = g.wet & ~valid.ravel()[parent_id]
        if fringe.any():
            neighbour = _nearest(valid)
            owners[fringe] = neighbour.ravel()[parent_id[fringe]]
        self.fringe = fringe
        self.active = (g.labels != 0) | g.wet
        self.origin = owners
        self.maximum_shift_mm = 0.0
        if fringe.any():
            source = np.array(np.unravel_index(parent_id[fringe], parent.shape))
            target = np.array(np.unravel_index(owners[fringe], parent.shape))
            self.maximum_shift_mm = float(
                np.linalg.norm(target - source, axis=0).max() * f.box.pitch
            )
        self.used = np.unique(owners[self.active])

    def sample(self, field):
        data = np.asarray(field)
        fixture = self.patch.fixture
        if data.shape != fixture.labels.shape:
            raise ValueError("Field on the wrong material grid")
        return data[self.grid.region].ravel()[self.origin]

    def sum_watts(self, values):
        a = np.asarray(values)
        if (
            a.shape != self.active.shape
            or a.dtype.kind not in "fiu"
            or np.any(a[~self.active] != 0)
            or not np.isfinite(a).all()
            or (a < 0).any()
        ):
            raise ValueError("Invalid cell power or power in an insulator")
        target = self.patch.grid.material.shape
        sums = np.bincount(
            self.origin.ravel(), weights=a.ravel(), minlength=mathprod(target)
        )
        result = np.zeros(self.patch.fixture.labels.shape)
        result[self.grid.region] = sums.reshape(target)
        return result
