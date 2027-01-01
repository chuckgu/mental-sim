"""Compare first actions on ten recorded practice trajectories before any rollout."""

from dataclasses import dataclass
from math import inf, isfinite

import numpy as np

from . import features as f
from .env import bounded

INTERVAL = 10_000
SHORT_UPDATES = 20_000
MAX_UPDATES = 40_000
TOLERANCE = 0.05
HORIZON = 20  # decisions, 2 seconds
PATIENTS = 10
MIN_TIMELY = 8
RELEASE_S = 5.0  # /2, used only for the teacher's valve-timing diagnostic
SCALE = np.array([1, 10, 10, 10, 7, 80000, 14, 14, 14, 100, 1, 1, 120])


def trial(teacher, predicted):
    """One case. Later commands after a premature report are diagnostic only."""
    teacher = np.asarray(teacher)
    predicted = np.asarray(predicted)
    if (
        teacher.ndim != 2
        or teacher.shape[1] != len(f.ACTION_NAMES)
        or not len(teacher)
        or teacher.shape != predicted.shape
    ):
        raise ValueError("Unpaired practice observations")
    # Map the first action of each chunk through the live adapter, including
    # Boolean thresholds and the separate suction workspace.
    decoded = np.stack([f.action(f.reply(bounded(a))) for a in predicted])
    ref = np.flatnonzero(teacher[:, 13:15].sum(axis=1))
    said = np.flatnonzero(decoded[:, 13:15].sum(axis=1))
    if len(ref) and (len(ref) != 1 or ref[0] != len(teacher) - 1):
        raise ValueError("A report must end a teacher trace")
    stop = len(teacher) - len(ref)
    difference = np.minimum(
        1.0, np.abs(teacher[:stop, :13] - decoded[:stop, :13]) / SCALE
    )
    error = difference.mean(axis=1)
    error[said[said < stop]] = 1.0
    expected = int(ref[0]) if len(ref) else None
    first = int(said[0]) if len(said) else None
    paired = first is not None and expected is not None
    shift = first - expected if paired else None
    timely = paired and abs(shift) <= HORIZON
    content = paired and np.array_equal(decoded[first, 13:], teacher[expected, 13:])
    # Keep the teacher's controls up to the learner's report. This isolates a
    # time shift. Only a live rollout can score release after the last cut.
    shut = at_first = None
    if expected is not None and teacher[expected, 13]:
        opened = np.flatnonzero(teacher[:expected, 10:12].any(axis=1))
        start = int(opened[-1]) + 1 if len(opened) else 0
        shut = (expected - start) / 10
        if first is not None and decoded[first, 13]:
            at_first = max(0, first - start) / 10
    return dict(
        motion_error=float(error.mean()) if len(error) else 0.0,
        teacher_shut_s=shut,
        shut_at_first_s=at_first,
        short_if_early=timely and at_first is not None and at_first < RELEASE_S <= shut,
        teacher_s=expected / 10 if expected is not None else None,
        predicted_s=first / 10 if first is not None else None,
        delta_s=shift / 10 if paired else None,
        early=first is not None and (not paired or shift < -HORIZON),
        missing=expected is not None and first is None,
        timely=timely,
        content_correct=content,
        match=timely and content,
        teacher=f.reply(teacher[expected])["report"] if expected is not None else None,
        predicted=f.reply(decoded[first])["report"] if first is not None else None,
    )


def metrics(rows):
    if not rows:
        raise ValueError("No practice cases")
    mae = float(np.mean([r["motion_error"] for r in rows]))
    n = len(rows)
    matched = sum(r["match"] for r in rows)
    leads = [
        -r["delta_s"] for r in rows if r["delta_s"] is not None and r["delta_s"] < 0
    ]
    return dict(
        patients=n,
        matched=matched,
        timely=sum(r["timely"] for r in rows),
        before=len(leads),
        before_within=sum(t <= HORIZON / 10 for t in leads),
        short_if_early=sum(r["short_if_early"] for r in rows),
        max_lead_s=max(leads, default=None),
        content_correct=sum(r["content_correct"] for r in rows),
        early=sum(r["early"] for r in rows),
        wrong=sum(r["timely"] and not r["match"] for r in rows),
        missing=sum(r["missing"] for r in rows),
        no_teacher=sum(r["teacher"] is None for r in rows),
        motion_error=mae,
        score=(mae + (n - matched) / n) / 2,
        trials=rows,
    )


def passes(result):
    """Timing controls access to simulation. Contents affect selection and scoring."""
    return result["patients"] == PATIENTS and result["timely"] >= MIN_TIMELY


def budget(second, minimum):
    """Use the score at 20k, even when the 10k checkpoint was better."""
    if not 0 <= minimum <= second <= 1:
        raise ValueError("Invalid pilot scores")
    return SHORT_UPDATES if second <= (1 + TOLERANCE) * minimum else MAX_UPDATES


@dataclass
class Selection:
    """Keep the earliest exact minimum through the assigned last check."""

    limit: int = MAX_UPDATES
    step: int = 0
    best: float = inf
    best_step: int = 0

    @property
    def stop(self):
        return self.step >= self.limit

    def observe(self, step, score):
        if (
            self.stop
            or step != self.step + INTERVAL
            or not isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Unexpected validation step or error")
        self.step = step
        if score < self.best:
            self.best, self.best_step = score, step
            return True
        return False
