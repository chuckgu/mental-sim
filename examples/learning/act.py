"""Local LeRobot ACT with one executed action per 10 Hz decision.

Both input conditions use identical chunk starts. Practice trajectories supply
only the selection error, never the optimizer, padding, or scaling statistics.
"""

import base64
import json
import math
import os
from pathlib import Path
import random
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from . import batches, convert, countdown, features as f, history, records, validation
from .batches import Prefix
from .env import bounded


SEED = 1729
BATCH = 8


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


def configuration(device, pretrained, past=False, *, timed=False):
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.act.configuration_act import ACTConfig

    layout = dataset_to_policy_features(f.schema())
    if past:
        layout[f.STATE].shape = (len(f.STATE_NAMES) + history.WIDTH,)
    output = {f.ACTION: layout.pop(f.ACTION)}
    if timed:
        output[f.ACTION].shape = (countdown.WIDTH,)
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


class Trainer:
    """The timing run and the comparison perform the same ACT update."""

    def __init__(self, device, pretrained, past, *, timed=False):
        configure(device)
        from lerobot.policies.act.modeling_act import ACTPolicy

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        self.rng = torch.Generator().manual_seed(SEED)
        self.device = device
        cfg = configuration(device, pretrained, past, timed=timed)
        self.policy = ACTPolicy(cfg).train().to(device)
        # Saved checkpoints include the trained backbone. Reload fully offline.
        cfg.pretrained_backbone_weights = None
        preset = cfg.get_optimizer_preset()
        self.optimizer = preset.build(self.policy.get_optim_params())
        self.clip = preset.grad_clip_norm

    def update(self, dataset, size):
        ids = dataset.sample(size, self.rng)
        batch = dataset.batch(ids, self.device)
        self.optimizer.zero_grad(set_to_none=True)
        loss, _ = countdown.loss(self.policy, batch)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise ValueError("ACT loss is not finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy.parameters(), self.clip, error_if_nonfinite=True
        )
        self.optimizer.step()
        return value


@torch.inference_mode()
def predict(policy, data, states, device, size):
    """Teacher-forced observations, first action only. No VAE teacher inputs."""
    was_training = policy.training
    try:
        policy.eval()
        predicted = []
        for start in range(0, len(states), size):
            ids = torch.arange(start, min(start + size, len(states)))
            inputs = {
                f.CAMERA: data.frames(ids, device),
                f.STATE: states[ids].to(device),
            }
            predicted.append(policy.predict_action_chunk(inputs)[:, 0].contiguous())
        return torch.cat(predicted).cpu()
    finally:
        policy.train(was_training)


def validate(policy, data, states, actions, device, size):
    first = predict(policy, data, states, device, size)
    commands = countdown.command((first * actions["std"] + actions["mean"]).numpy())
    return validation.metrics(
        [
            validation.trial(data.actions[a:b].numpy(), commands[a:b])
            for a, b in data.spans
        ]
    )


def fit(
    dataset,
    dst,
    episodes,
    *,
    steps=None,
    batch_size=BATCH,
    device="cuda",
    pretrained=True,
    past=False,
    practice=None,
    keep_short=False,
    timed=False,
):
    """Save the earliest best checkpoint, plus the pilot's best through 20k."""
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    if practice is not None:
        if practice.key != records.PRACTICE:
            raise ValueError("Validation requires a separate practice dataset")
        if steps is None:
            steps = validation.MAX_UPDATES
        if steps not in (validation.SHORT_UPDATES, validation.MAX_UPDATES):
            raise ValueError("Use the registered training budgets")
    elif steps is None:
        raise ValueError("A study needs practice trajectories")
    if keep_short and (practice is None or not past or steps != validation.MAX_UPDATES):
        raise ValueError("Keep a prefix only for the full history pilot")
    if min(steps, batch_size) < 1:
        raise ValueError("Choose a positive batch size and number of updates")
    configure(device)
    trainer = Trainer(device, pretrained, past, timed=timed)
    cfg = trainer.policy.config
    dataset = Prefix(dataset, episodes, cfg.chunk_size, past=past, timed=timed)
    if practice is not None:
        states = batches.for_inference(practice, dataset.stats)
    checks = []
    choice = validation.Selection(limit=steps)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        path = Path(tmp) / "checkpoint"
        short = Path(tmp) / "short"
        start = perf_counter()

        def metadata(step, loss):
            result = dict(
                episodes=episodes,
                frames=len(dataset),
                history=past,
                seed=SEED,
                steps=step,
                best_step=choice.best_step if checks else step,
                checks=list(checks),
                batch_size=batch_size,
                chunk=cfg.chunk_size,
                n_obs_steps=cfg.n_obs_steps,
                decisions=dataset.decisions,
                n_action_steps=cfg.n_action_steps,
                pretrained=pretrained,
                last_loss=loss,
                elapsed_s=perf_counter() - start,
                device=device,
            )
            if timed:
                result["report_seconds"] = dict(
                    cap=countdown.CAP_S, below=countdown.REPORT_S
                )
            stats = {
                k: {n: x.tolist() for n, x in fields.items()}
                for k, fields in dataset.stats.items()
            }
            (path / "normalization.json").write_text(records.dump(stats) + "\n")
            (path / "training.json").write_text(records.dump(result) + "\n")
            return result

        for step in range(1, steps + 1):
            loss = trainer.update(dataset, batch_size)
            if step % 100 == 0 or step == steps:
                print(
                    f"{episodes} demos, history={past}, update {step}/{steps}, loss {loss:.5g}",
                    flush=True,
                )
            if practice is None or step % validation.INTERVAL:
                continue
            check = validate(
                trainer.policy,
                practice,
                states,
                dataset.stats[f.ACTION],
                device,
                batch_size,
            )
            checks.append(dict(check, step=step))
            if choice.observe(step, check["score"]):
                trainer.policy.save_pretrained(path)
            print(
                f"Update {step}, timely {check['timely']}/{check['patients']}, "
                f"exact {check['matched']}, score {check['score']:.6g}, "
                f"motion error {check['motion_error']:.5g}, best {choice.best_step}",
                flush=True,
            )
            if keep_short and step == validation.SHORT_UPDATES:
                # Snapshot even if the lowest score so far came at the first check.
                metadata(step, loss)
                copytree(path, short)
        if practice is None:
            trainer.policy.save_pretrained(path)
        result = metadata(step, loss)
        if keep_short:
            short.rename(path / "short")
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
        stats = json.loads((folder / "normalization.json").read_text())
        self.stats = {
            k: {
                name: torch.tensor(value, dtype=torch.float32)
                for name, value in fields.items()
            }
            for k, fields in stats.items()
        }
        self.state = batches.LiveState(self.stats)
        timed = self.stats[f.ACTION]["mean"].numel() == countdown.WIDTH
        cfg = configuration(device, False, batches.PAST in self.stats, timed=timed)
        self.policy = ACTPolicy.from_pretrained(
            folder, config=cfg, local_files_only=True, strict=True
        ).eval()

    def reset(self):
        self.policy.reset()
        self.state.reset()

    @torch.inference_mode()
    def __call__(self, obs):
        values = dict(obs)
        png = base64.b64decode(values.pop("rgb_png"), validate=True)
        inputs = {
            f.CAMERA: batches.images(convert.rgb(png)[None], self.device),
            f.STATE: self.state(f.state(values))[None].to(self.device),
        }
        pred = self.policy.select_action(inputs)[0].cpu()
        stats = self.stats[f.ACTION]
        raw = (pred * stats["std"] + stats["mean"]).numpy()
        return f.reply(bounded(countdown.command(raw)))
