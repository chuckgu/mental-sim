"""Fixed-length history from public observations only, at the task's 10 Hz.

The first 120 cells end on whole seconds from the start. The other 30
cover the last 15 seconds in half-second intervals, ending now. In each
complete interval sample position, rpm, valves and water height at the end,
and integrate wrist-force magnitude over every 2 ms arm sample.
"""

import numpy as np

from . import features as f

FIELDS = (
    "valid",
    "x_mm",
    "y_mm",
    "z_mm",
    "force_n",
    "rpm",
    "inflow",
    "valve",
    "height_cm",
)
SECONDS = 120
RECENT = 30
SLOTS = SECONDS + RECENT
WIDTH = SLOTS * len(FIELDS)
WHOLE = np.arange(1, SECONDS + 1) * 10
AGES = np.arange(RECENT - 1, -1, -1) * 5
DURATION = np.repeat([10, 5], [SECONDS, RECENT])


def _samples(states, start):
    x = np.asarray(states, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != len(f.STATE_NAMES) or len(x) == 0:
        raise ValueError("Expected unscaled public state vectors")
    if start + len(x) > 10 * SECONDS + 1 or not np.allclose(
        x[:, 0], np.arange(start, start + len(x)) / 10, atol=1e-5, rtol=0
    ):
        raise ValueError("Expected consecutive decisions starting at zero")
    arm = x[:, 11:].reshape(len(x), 50, 8)
    force = np.linalg.norm(arm[:, :, 3:6].astype(np.float64), axis=2).mean(axis=1)
    return np.column_stack((x[:, 1:4], force, arm[:, -1, 6], x[:, 8], x[:, 9], x[:, 7]))


def _windows(samples, integral, now):
    # The time axis is explicitly one-sided. A valid zero is distinct from padding.
    full = np.broadcast_to(WHOLE, (len(now), SECONDS))
    ends = np.column_stack((full, now[:, None] - AGES))
    valid = (ends >= DURATION) & (ends <= now[:, None])
    ends[~valid] = 0
    start = np.maximum(0, ends - DURATION)
    out = np.zeros((*ends.shape, len(FIELDS)), dtype=np.float32)
    out[:, :, 0] = valid
    out[:, :, 1:] = samples[ends]
    out[:, :, 4] = (integral[ends] - integral[start]) / DURATION
    out[~valid] = 0
    return out


def sequence(states):
    """Batch path for one trajectory, used before chunk sampling."""
    kept = _samples(states, 0)
    return _windows(kept, kept[:, 3].cumsum(), np.arange(len(kept)))


class Trail:
    """The live counterpart. Receives no commands or referee identifiers."""

    def __init__(self):
        self.samples = np.empty((10 * SECONDS + 1, len(FIELDS) - 1))
        self.integral = np.empty(len(self.samples))
        self.reset()

    def reset(self):
        self.count = 0

    def observe(self, state):
        i = self.count
        self.samples[i] = _samples(np.asarray(state)[None], i)[0]
        self.integral[i] = self.samples[i, 3] + (self.integral[i - 1] if i else 0)
        self.count += 1
        return _windows(self.samples, self.integral, np.array([i]))[0]
