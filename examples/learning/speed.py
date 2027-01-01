"""Estimate the pilot and both possible ACT comparisons without drawing patients or saving weights.

Run `python -m examples.learning.speed` on an available CUDA device. This
measures steady-state updates and practice checks. It excludes simulation,
conversion, initial data loading, checkpoint I/O and examination time.
"""

import json
from time import perf_counter

import numpy as np
import torch

from . import act, batches, features as f, validation

# A planning estimate, replaced by elapsed wall times in training.json.
DECISIONS = 396


class Example(batches.Frames):
    """Exercise the same cache, normalization, chunking and report sampling."""

    def __init__(self, count):
        rng = np.random.default_rng(act.SEED)
        self.key = "synthetic-timing"
        self.spans = [(0, count)]
        self.cache = rng.integers(256, size=(count, 360, 360, 3), dtype=np.uint8)
        x = rng.random((count, len(f.STATE_NAMES)), dtype=np.float32)
        x[:, 0] = np.arange(count) / 10
        x[:, 8:10] = np.rint(x[:, 8:10])
        y = np.zeros((count, len(f.ACTION_NAMES)), dtype=np.float32)
        y[:-1, :13] = rng.random((count - 1, 13))
        y[:-1, [0, 10, 11]] = np.rint(y[:-1, [0, 10, 11]])
        y[:-1, 5] *= 80000
        y[:-1, 12] *= -120
        y[-1, [13, 15, 18]] = 1
        self.states = torch.from_numpy(x)
        self.actions = torch.from_numpy(y)
        self._history = None


def measure(example, past, *, device="cuda", warmup=12, steps=100):
    def now():
        if device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    # The architecture and optimizer are unchanged by local random weights.
    trainer = act.Trainer(device, False, past)
    data = batches.Prefix(example, 1, trainer.policy.config.chunk_size, past=past)
    for _ in range(warmup):
        trainer.update(data, act.BATCH)
    start = now()
    for _ in range(steps):
        trainer.update(data, act.BATCH)
    elapsed = now() - start
    states = data.values[f.STATE]
    act.predict(trainer.policy, example, states[: act.BATCH], device, act.BATCH)
    start = now()
    act.validate(
        trainer.policy, example, states, data.stats[f.ACTION], device, act.BATCH
    )
    return dict(
        history=past,
        update_s=elapsed / steps,
        check_per_case_s=now() - start,
        warmup=warmup,
        timed_updates=steps,
        decisions=len(data),
    )


def estimate(rows):
    if len(rows) != 2 or {row["history"] for row in rows} != {False, True}:
        raise ValueError("Measure both input conditions")

    def hours(history, steps):
        row = next(r for r in rows if r["history"] == history)
        seconds = (
            steps * row["update_s"]
            + (steps // validation.INTERVAL)
            * validation.PATIENTS
            * row["check_per_case_s"]
        )
        return seconds / 3600

    pilot = hours(True, validation.MAX_UPDATES)
    # The six-model comparison uses the same pilot, truncated to 20k.
    six = (
        pilot
        + 3 * hours(False, validation.SHORT_UPDATES)
        + 2 * hours(True, validation.SHORT_UPDATES)
    )
    four = 2 * (hours(False, validation.MAX_UPDATES) + pilot)
    return dict(
        pilot_h=pilot,
        six_models_h=six,
        four_models_h=four,
        over_six_hours=max(six, four) > 6,
    )


def main():
    act.configure("cuda")
    example = Example(DECISIONS)
    rows = [measure(example, past) for past in (False, True)]
    print(json.dumps(dict(measurements=rows, **estimate(rows)), indent=2))


if __name__ == "__main__":
    main()
