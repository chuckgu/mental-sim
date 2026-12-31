"""A local ACT baseline with one decision per observation.

The official LeRobot network, loss, action horizon and optimizer are kept.
Prefix sampling, normalization and padding are explicit so that the smaller
cohorts never see a future episode, even through a normalization constant.
"""

import base64
import json
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import features as f
from . import convert, records
from .env import bounded


SEED = 1729
STEPS = 10000
BATCH = 8
# ImageNet normalization for the default ResNet-18 backbone.
MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]


def configure(device):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
    )
    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError(f"Requested ACT device unavailable: {device}")


def image(rgb):
    frame = (
        torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float().div_(255.0)
    )
    return (frame - MEAN) / STD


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


class Prefix(torch.utils.data.Dataset):
    """Read only the first N episodes. End padding stays inside the episode."""

    def __init__(self, dataset, episodes, chunk):
        data = convert.dataset_class()(
            convert.LOCAL, root=dataset, video_backend="pyav"
        )
        if not 1 <= episodes <= data.num_episodes or data.fps != 10 or chunk < 1:
            raise ValueError("Invalid episode count, frequency or horizon")
        for name, spec in f.schema().items():
            if (
                data.features[name]["names"] != spec["names"]
                or tuple(data.features[name]["shape"]) != spec["shape"]
            ):
                raise ValueError(f"Wrong feature layout: {name}")
        ends = np.array(
            [data.meta.episodes[i]["dataset_to_index"] for i in range(episodes)]
        )
        n = int(ends[-1])
        selected = data.hf_dataset.select(range(n)).with_format(None)
        self.pictures = selected.select_columns([f.CAMERA])
        table = selected.select_columns(
            [f.STATE, f.ACTION, "episode_index"]
        ).with_format("numpy")
        indices = table["episode_index"][:]
        self.ends = ends[indices]
        if not np.array_equal(
            indices, np.repeat(np.arange(episodes), np.diff(np.r_[0, ends]))
        ):
            raise ValueError("Non-contiguous demonstration episodes")
        self.stats = {}
        self.chunk = chunk
        self.values = {}
        for key in (f.STATE, f.ACTION):
            raw = torch.tensor(table[key][:], dtype=torch.float32)
            if key == f.ACTION:
                self.decisions = decisions(raw)
            self.stats[key] = constants(raw)
            self.values[key] = normalize(raw, self.stats[key])

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        steps = torch.arange(i, i + self.chunk)
        end = int(self.ends[i])
        return {
            f.CAMERA: image(self.pictures[i][f.CAMERA]),
            f.STATE: self.values[f.STATE][i],
            f.ACTION: self.values[f.ACTION][steps.clamp(max=end - 1)],
            "action_is_pad": steps >= end,
        }


def configuration(device, pretrained):
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.act.configuration_act import ACTConfig

    layout = dataset_to_policy_features(f.schema())
    output = {f.ACTION: layout.pop(f.ACTION)}
    cfg = ACTConfig(
        input_features=layout,
        output_features=output,
        device=device,
        n_obs_steps=1,
        n_action_steps=1,
        push_to_hub=False,
    )
    if not pretrained:
        cfg.pretrained_backbone_weights = None
    return cfg


def fit(
    dataset,
    dst,
    episodes,
    *,
    steps=STEPS,
    batch_size=BATCH,
    device="cuda",
    pretrained=True,
):
    """Train, then atomically expose the complete checkpoint and its own statistics."""
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    if min(steps, batch_size) < 1:
        raise ValueError("Choose a positive batch size and number of updates")
    configure(device)
    from lerobot.policies.act.modeling_act import ACTPolicy

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    cfg = configuration(device, pretrained)
    dataset = Prefix(dataset, episodes, cfg.chunk_size)
    policy = ACTPolicy(cfg).train().to(device)
    preset = cfg.get_optimizer_preset()
    optimizer = preset.build(policy.get_optim_params())
    batches = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    completed = 0
    while completed < steps:
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = policy({k: v.to(device) for k, v in batch.items()})
            if not math.isfinite(float(loss.detach())):
                raise ValueError("ACT loss is not finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                policy.parameters(), preset.grad_clip_norm, error_if_nonfinite=True
            )
            optimizer.step()
            completed += 1
            if completed % 100 == 0 or completed == steps:
                print(
                    f"{episodes} demos, update {completed}/{steps}, loss {loss.item():.5g}",
                    flush=True,
                )
            if completed == steps:
                break
    result = dict(
        episodes=episodes,
        frames=len(dataset),
        seed=SEED,
        steps=steps,
        batch_size=batch_size,
        chunk=cfg.chunk_size,
        n_obs_steps=cfg.n_obs_steps,
        decisions=dataset.decisions,
        n_action_steps=cfg.n_action_steps,
        pretrained=pretrained,
        last_loss=loss.item(),
        device=device,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        path = Path(tmp) / "checkpoint"
        # All the backbone weights now live in the checkpoint. Load it offline.
        cfg.pretrained_backbone_weights = None
        policy.save_pretrained(path)
        stats = {
            k: {n: x.tolist() for n, x in fields.items()}
            for k, fields in dataset.stats.items()
        }
        (path / "normalization.json").write_text(records.dump(stats) + "\n")
        (path / "training.json").write_text(records.dump(result) + "\n")
        path.rename(dst)
    return result


class TeacherClone:
    """An inference-only model. It has no reference policy and no simulator access."""

    def __init__(self, folder, device="cpu"):
        configure(device)
        from lerobot.policies.act.modeling_act import ACTPolicy

        self.device = device
        folder = Path(folder)
        if not (folder / "model.safetensors").is_file():
            raise FileNotFoundError(folder)
        cfg = configuration(device, False)
        self.policy = ACTPolicy.from_pretrained(
            folder, config=cfg, local_files_only=True, strict=True
        ).eval()
        stats = json.loads((folder / "normalization.json").read_text())
        self.stats = {
            k: {
                name: torch.tensor(value, dtype=torch.float32)
                for name, value in fields.items()
            }
            for k, fields in stats.items()
        }

    def reset(self):
        self.policy.reset()

    @torch.inference_mode()
    def __call__(self, obs):
        values = dict(obs)
        png = base64.b64decode(values.pop("rgb_png"), validate=True)
        state = normalize(
            torch.tensor(f.state(values), dtype=torch.float32), self.stats[f.STATE]
        )
        inputs = {
            f.CAMERA: image(convert.rgb(png))[None].to(self.device),
            f.STATE: state[None].to(self.device),
        }
        pred = self.policy.select_action(inputs)[0].cpu()
        stats = self.stats[f.ACTION]
        return f.reply(bounded((pred * stats["std"] + stats["mean"]).numpy()))
