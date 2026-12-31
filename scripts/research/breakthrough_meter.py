"""Shaft power seen at the wrist clock. This does not change the cut.

Each trial has its own sequence independent of wrist and marker noise.
Scaling a given sequence gives paired perturbations. Nothing is shifted
backwards in time, including in the time-aligned comparison.
"""

from math import isfinite
import numpy as np

from .breakthrough_trace import selected

PRIMARY_SD = 0.5
DELTA_MS = 30
SENSITIVITY = (0.0, PRIMARY_SD, 1.0, 2.0)


def seeds():
    return {
        j: 900 + i for i, j in enumerate(selected("develop") + selected("evaluate"))
    }


def measure(arm, seed, *, sd=PRIMARY_SD, delay_ms=0, align=False):
    """Independent additive Gaussian watts per 2 ms. Keep negative readings."""
    if (
        not isfinite(sd)
        or sd < 0
        or type(delay_ms) is not int
        or delay_ms < 0
        or delay_ms % 2
        or arm.ndim != 2
        or arm.shape[1] != 7
        or seed is None
    ):
        raise ValueError(
            "Need seven channels, fixed seed, finite noise and whole 2 ms delay"
        )
    result = arm.astype(float, copy=True)
    result[:, 6] += np.random.default_rng(seed).normal(0.0, sd, len(arm))
    if delay_ms:
        n = delay_ms // 2
        pending = result[:, 3 if align else 6 :]
        pending[n:] = pending[:-n].copy()
        pending[:n] = 0.0
    return result
