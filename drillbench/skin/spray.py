"""Timed surface films, independent of the position of the light spot."""

from dataclasses import dataclass
import math
import numpy as np

from ..studio.bioheat import disk
from .heat import SPRAY, POOL, Boundary


@dataclass(frozen=True)
class Spray:
    """Time measured from first deposition of coolant on the patch.

    start_ms is an optional delay before spraying. delay_ms is measured
    from the end of spraying to the light pulse. A given centre overrides
    the illustrative handpiece tilt model, as for measured alignment.
    """

    duration_ms: float = 30.0
    delay_ms: float = 20.0
    start_ms: float = 0.0
    center_mm: tuple[float, float] | None = None
    diameter_mm: float | None = None
    pool_ms: float = 200.0
    offset_mm: tuple[float, float] = (0.0, 0.0)
    lever_mm: float = 30.0
    spray: Boundary = SPRAY
    pool: Boundary = POOL

    def __post_init__(self):
        if (
            not all(
                0 <= t < math.inf
                for t in (self.duration_ms, self.delay_ms, self.start_ms, self.pool_ms)
            )
            or not math.isfinite(self.lever_mm)
            or (self.diameter_mm is not None and not 0 < self.diameter_mm < math.inf)
        ):
            raise ValueError("Invalid spray dimensions or duration")
        for point in (self.offset_mm, self.center_mm):
            if point is not None and (
                len(point) != 2 or not all(map(math.isfinite, point))
            ):
                raise ValueError("Expected finite x,y spray coordinates")

    def center(self, beam):
        if self.center_mm is not None:
            return np.asarray(self.center_mm)
        shift = self.lever_mm * math.tan(math.radians(beam.tilt_deg))
        return (
            np.asarray(beam.center_mm) + np.asarray(self.offset_mm) + shift * beam.axes
        )

    def width(self, ms=None):
        # Aguilar et al. (2001), 0.8 mm ScleroPLUS, maximum continuous
        # wet diameter at t=70 ms. Assume constant wetted area per ms
        # before full development. A supplied diameter is a fixed mask.
        if self.diameter_mm is not None:
            return self.diameter_mm
        t = self.duration_ms if ms is None else ms
        return 23.0 * math.sqrt(min(1.0, max(t, 0.0) / 70.0))

    def coverage(self, mesh, beam, ms=None):
        x, y = self.center(beam)
        h = mesh.pitch_mm
        _, ny, nx = mesh.shape

        def axis(n):
            return (np.arange(n) + 0.5 - 0.5 * n) * h

        return disk(axis(ny) - y, axis(nx) - x, h, self.width(ms) * 0.5)
