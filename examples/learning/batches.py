"""Pair identical ACT decision samples across input conditions.

Read local LeRobot rows once. Normalize from the selected training prefix.
Neither the practice archive nor the rest of the draw supplies statistics.
"""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from . import convert, countdown, features as f, history, records

# The default ACT backbone uses ImageNet channel statistics.
MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]
PAST = "history"


@lru_cache(maxsize=2)
def _channels(device):
    return MEAN.to(device), STD.to(device)


def images(rgb, device):
    x = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    mean, std = _channels(device)
    return (x - mean) / std


def constants(x):
    return dict(mean=x.mean(0), std=x.std(0, correction=0).clamp(min=1.0e-8))


def normalize(x, stats):
    return (x - stats["mean"]) / stats["std"]


def decisions(actions):
    """Teacher commands in this prefix, independent of outcomes or hidden state."""
    by_name = dict(zip(f.ACTION_NAMES, actions.T, strict=True))
    report = (by_name["opened"] + by_name["handoff"]) > 0
    closed = (by_name["irrigation"] == 0) & (by_name["valve"] == 0)
    return dict(
        report=int(report.sum()),
        opened=int(by_name["opened"].sum()),
        handoff=int(by_name["handoff"].sum()),
        dura=int(by_name["dura"].sum()),
        both_closed=int((closed & ~report).sum()),
        mouth_below_surface=int(((by_name["mouth_z"] < 0) & ~report).sum()),
    )


def key(path):
    return json.loads((Path(path) / "verification.json").read_text())["key"]


class Frames:
    """One local split. An optional disposable pixel cache avoids repeated PNG decoding."""

    def __init__(self, path, *, cache=None):
        self.key = key(path)
        data = convert.dataset_class()(convert.LOCAL, root=path, video_backend="pyav")
        if data.fps != 10 or data.num_episodes < 1:
            raise ValueError("Expected 10 Hz LeRobot episodes")
        for name, spec in f.schema().items():
            if (
                data.features[name]["names"] != spec["names"]
                or tuple(data.features[name]["shape"]) != spec["shape"]
            ):
                raise ValueError(f"Wrong feature layout: {name}")
        ends = [
            int(data.meta.episodes[i]["dataset_to_index"])
            for i in range(data.num_episodes)
        ]
        self.spans = list(zip([0] + ends[:-1], ends, strict=True))
        rows = data.hf_dataset.with_format(None)
        self.pictures = rows.select_columns([f.CAMERA])
        table = rows.select_columns([f.STATE, f.ACTION, "episode_index"]).with_format(
            "numpy"
        )
        if not np.array_equal(
            table["episode_index"][:],
            np.repeat(np.arange(len(ends)), np.diff([0] + ends)),
        ):
            raise ValueError("Non-contiguous demonstration episodes")
        self.states = torch.tensor(table[f.STATE][:], dtype=torch.float32)
        self.actions = torch.tensor(table[f.ACTION][:], dtype=torch.float32)
        self._history = None
        self.cache = None
        if cache:
            self.cache = np.lib.format.open_memmap(
                cache, mode="w+", dtype=np.uint8, shape=(len(rows), 360, 360, 3)
            )
            for i, row in enumerate(self.pictures):
                self.cache[i] = np.asarray(row[f.CAMERA])
            self.cache.flush()
            self.pictures = None

    def frames(self, ids, device):
        if self.cache is None:
            pixels = np.stack(
                [np.asarray(self.pictures[int(i)][f.CAMERA]) for i in ids]
            )
        else:
            pixels = self.cache[ids.numpy()]
        return images(pixels, device)

    def histories(self):
        if self._history is None:
            self._history = torch.cat(
                [
                    torch.from_numpy(history.sequence(self.states[start:end].numpy()))
                    for start, end in self.spans
                ]
            )
        return self._history


def context_stats(past):
    """Pool each measured quantity over the valid training slots only."""
    valid = past[past[:, :, 0] > 0]
    stats = dict(
        mean=torch.zeros(len(history.FIELDS)), std=torch.ones(len(history.FIELDS))
    )
    if len(valid):
        moments = constants(valid[:, 1:])
        for name in stats:
            stats[name][1:] = moments[name]
    return stats


def state_vector(states, stats, past=None):
    x = normalize(states, stats[f.STATE])
    if PAST not in stats:
        return x
    z = normalize(past, stats[PAST])
    z[past[:, :, 0] == 0] = 0
    return torch.cat([x, z.flatten(1)], dim=1)


def for_inference(data, stats):
    past = data.histories() if PAST in stats else None
    return state_vector(data.states, stats, past)


class LiveState:
    def __init__(self, stats):
        self.stats = stats
        self.trail = history.Trail() if PAST in stats else None

    def reset(self):
        if self.trail is not None:
            self.trail.reset()

    def __call__(self, raw):
        past = None
        if self.trail is not None:
            past = torch.from_numpy(self.trail.observe(raw))[None]
        return state_vector(
            torch.as_tensor(raw, dtype=torch.float32)[None], self.stats, past
        )[0]


class Prefix(torch.utils.data.Dataset):
    def __init__(self, dataset, episodes, chunk, *, past=False, timed=False):
        source = dataset.key if isinstance(dataset, Frames) else key(dataset)
        if source == records.PRACTICE:
            raise ValueError("Cannot train on the practice split")
        self.source = data = dataset if isinstance(dataset, Frames) else Frames(dataset)
        if not 1 <= episodes <= len(data.spans) or chunk < 1:
            raise ValueError("Invalid number of episodes or chunk length")
        spans = data.spans[:episodes]
        n = spans[-1][1]
        self.ends = torch.cat([torch.full((end - start,), end) for start, end in spans])
        self.horizon = torch.arange(chunk)
        raw = data.states[:n]
        actions = data.actions[:n]
        self.labelled = None
        targets = actions
        if timed:
            targets, self.labelled = countdown.targets(actions, self.ends)
        stat = constants(actions)
        if timed:
            # No zeros from the unlabelled part of a trajectory in these moments.
            content = constants(targets[self.labelled, countdown.CONTENT])
            seconds = constants(targets[:, -1:])
            for name in stat:
                stat[name] = torch.cat((stat[name][:13], content[name], seconds[name]))
        self.stats = {f.STATE: constants(raw), f.ACTION: stat}
        scaled = normalize(targets, stat)
        if timed:
            # ACT's training-only VAE also reads actions. Give it no unlabelled content.
            scaled[~self.labelled, countdown.CONTENT] = 0
        context = None
        if past:
            context = data.histories()[:n]
            self.stats[PAST] = context_stats(context)
        self.values = {
            f.STATE: state_vector(raw, self.stats, context),
            f.ACTION: scaled,
        }
        self.decisions = decisions(actions)
        reports = actions[:, 13:15].sum(dim=1) > 0
        self.reports = torch.nonzero(reports).flatten()
        self.motion = torch.nonzero(~reports).flatten()

    def __len__(self):
        return len(self.ends)

    def sample(self, size, rng):
        """One report start per eight samples, with replacement and a paired RNG."""
        if not len(self.motion) or not len(self.reports):
            return torch.randint(len(self), (size,), generator=rng)
        count = size // 8
        commands = self.motion[
            torch.randint(len(self.motion), (size - count,), generator=rng)
        ]
        reports = self.reports[
            torch.randint(len(self.reports), (count,), generator=rng)
        ]
        ids = torch.cat([commands, reports])
        return ids[torch.randperm(size, generator=rng)]

    def batch(self, ids, device):
        end = self.ends[ids, None]
        steps = ids[:, None] + self.horizon
        index = torch.minimum(steps, end - 1)
        batch = {
            f.CAMERA: self.source.frames(ids, device),
            f.STATE: self.values[f.STATE][ids].to(device),
            f.ACTION: self.values[f.ACTION][index].to(device),
            "action_is_pad": (steps >= end).to(device),
        }
        if self.labelled is not None:
            batch[countdown.MASK] = (self.labelled[index] & (steps < end)).to(device)
        return batch

    def __getitem__(self, i):
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return {k: v[0] for k, v in self.batch(torch.tensor([i]), "cpu").items()}
