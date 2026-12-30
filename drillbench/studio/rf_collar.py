"""Conservative thermal contact for a prescribed electrode wrap.

An extra hydraulic surface cell is a heat-transfer face of a real parcel.
It never gets its own independent capacity, moisture or dose. Grouped
reduction in a fixed order avoids write races even when many faces touch.
"""

import numpy as np

from ..engine import wp
from .current import FREE
from .rf_phase import PhaseExchange
from .thermometry import Tissue, PROPERTIES


@wp.kernel
def _extend(
    owner: wp.array(dtype=int),
    member: wp.array(dtype=int),
    temperature: wp.array(dtype=wp.float64),
    capacity: wp.array(dtype=wp.float64),
    latent: wp.array(dtype=wp.float64),
    limit: wp.array(dtype=wp.float64),
    dry: wp.array(dtype=int),
):
    h = wp.tid()
    i = owner[h]
    j = member[h]
    temperature[j] = temperature[i]
    capacity[j] = capacity[i]
    latent[j] = wp.float64(0.0)
    limit[j] = wp.float64(0.0)
    dry[j] = 0


@wp.kernel
def _gather(
    owner: wp.array(dtype=int),
    member: wp.array(dtype=int),
    first: wp.array(dtype=int),
    old: wp.array(dtype=wp.float64),
    predicted: wp.array(dtype=wp.float64),
    above: wp.array(dtype=wp.float64),
    capacity: wp.array(dtype=wp.float64),
):
    group = wp.tid()
    i = owner[first[group]]
    c = capacity[i]
    t = old[i]
    # The common stencil used capacity[i] as a temporary divisor for
    # every member. Undo that weighting before the single phase update.
    change = (predicted[i] - t) * c + above[i]
    for h in range(first[group], first[group + 1]):
        j = member[h]
        change += (predicted[j] - t) * c + above[j]
        capacity[j] = wp.float64(0.0)
    target = t + change / c
    ceiling = wp.float64(100.0)
    above[i] = wp.max(wp.float64(0.0), target - ceiling) * c
    predicted[i] = wp.min(target, ceiling)


class Folding(PhaseExchange):
    """The patch sets the hydraulic wall and the external faces of the ligament."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.patch = None
        self._groups = 0
        self._stable_dt = self.field.maximum_dt

    def attach(self, patch):
        q = self.field
        family = self.labels
        stability = self._stable_dt
        groups = 0
        if patch is not None and patch.members.size:
            blocked = patch.blocked
            if (
                blocked.shape != self.carrier.water.box.shape
                or not np.array_equal(self.labels, patch.fixture.labels)
                or np.any(blocked & (self.carrier.water.kind.numpy() == FREE))
            ):
                raise ValueError("Contact cells must already displace liquid")
            family = self.labels.copy()
            family.ravel()[patch.members] = Tissue.LIGAMENT
            # Six faces, each bounded by twice the parcel conductivity
            # times edge length. Counting internal faces is conservative.
            p = PROPERTIES[Tissue.LIGAMENT]
            degree = 12 * p.conductivity * q.dx * 0.001 * (patch.max_copies + 1)
            stability = min(stability, p.capacity_j_mm3_k * q.dx**3 / degree)
            start = np.r_[0, np.flatnonzero(np.diff(patch.owner)) + 1, len(patch.owner)]
            groups = len(start) - 1

            def idx(a):
                return wp.array(
                    a.astype(np.int32, copy=False), dtype=int, device=q.device
                )

            self._mapping = (idx(patch.owner), idx(patch.members), idx(start))
        self.patch = patch
        self._groups = groups
        q.maximum_dt = stability
        q.material.assign(family)
        self.fraction = None
        q.share.zero_()
        q.has_source = False

    def _excite(self, power_w):
        if not self._groups:
            return
        q = self.field
        wp.launch(
            _extend,
            dim=len(self.patch.members),
            inputs=[
                *self._mapping[:2],
                q.temperature.flatten(),
                q.capacity.flatten(),
                self.latent.flatten(),
                self.limit.flatten(),
                self.dry.flatten(),
            ],
            device=q.device,
        )

    def _gather(self):
        if not self._groups:
            return
        q = self.field
        wp.launch(
            _gather,
            dim=self._groups,
            inputs=[
                *self._mapping,
                q.temperature.flatten(),
                q.second.flatten(),
                self.above.flatten(),
                q.capacity.flatten(),
            ],
            device=q.device,
        )
