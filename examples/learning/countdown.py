"""A dense time target for ACT. The public command stays 21 numbers wide."""

import numpy as np
import torch

from . import features as f

CAP_S = 10
REPORT_S = 0.5
HZ = 10
CONTENT = slice(13, 21)
FIELDS = (slice(13, 15), slice(15, 18), slice(18, 21))
WIDTH = len(f.ACTION_NAMES) + 1
MASK = "report_label"


def targets(actions, ends):
    """Use the last action in each training episode, never a reported verdict."""
    left = ends - 1 - torch.arange(len(actions))
    reports = actions[:, 13:15].sum(1)
    if not torch.equal(reports, (left == 0).to(reports.dtype)):
        raise ValueError("Expected exactly one final report per training episode")
    labelled = left <= HZ * CAP_S
    seconds = left.clamp(max=HZ * CAP_S).to(actions.dtype) / HZ
    y = torch.cat((actions, seconds[:, None]), dim=-1)
    y[labelled, CONTENT] = actions[ends[labelled] - 1, CONTENT]
    return y, labelled


def loss(policy, batch):
    """Keep LeRobot ACT's L1, padding and KL. Cancel only unlabelled content."""
    if MASK not in batch:
        return policy(batch)
    data = dict(batch)
    valid = data.pop(MASK)

    def mask(_module, _inputs, output):
        y, latent = output
        # The target here is neutral (zero after scaling) for unlabelled rows.
        # Substitution makes both the L1 term and its gradient exactly zero.
        content = torch.where(
            valid[..., None], y[..., CONTENT], data[f.ACTION][..., CONTENT]
        )
        return torch.cat((y[..., :13], content, y[..., 21:]), dim=-1), latent

    with policy.model.register_forward_hook(mask):
        return policy(data)


def command(raw):
    """Decode denormalized output identically for teacher traces and live inputs."""
    if raw.shape[-1] == len(f.ACTION_NAMES):
        return raw
    if raw.shape[-1] != WIDTH or not np.isfinite(raw).all():
        raise ValueError("Invalid time-to-report prediction")
    x = raw[..., :-1].copy()
    report = raw[..., -1] < REPORT_S
    for group in FIELDS:
        scores = raw[..., group]
        x[..., group] = np.logical_and(
            report[..., None],
            scores.argmax(axis=-1)[..., None] == np.arange(scores.shape[-1]),
        )
    return x
