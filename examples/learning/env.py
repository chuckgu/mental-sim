"""Gymnasium adapter for the Studio JSON line protocol. No Studio imports.

Use "train" (public demonstration draw) or "practice" for terminal rewards.
"evaluation" and "exam" keep one connection for the whole cohort. They return
a constant zero and the end reason, and never read a grade or a replay.
"""

import base64
import json
import logging
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np

from . import features as f
from .convert import rgb


CLOSE_TIMEOUT_S = 30.0
STUDIO = Path(__file__).resolve().parents[2] / "studio"
FORMAT = "drillbench.laminotomy-stream/1"
# The arm limits speed, not target position. The suction tube has its own box.
LOW = np.array(
    [0] + [-np.inf] * 3 + [0, 0, -7, -7, -7, 0, 0, 0, -120] + [0] * 8, dtype=np.float64
)
HIGH = np.array(
    [1] + [np.inf] * 3 + [7, 80000, 7, 7, 7, 100, 1, 1, 0] + [1] * 8, dtype=np.float64
)


def bounded(values):
    """Project numeric predictions into the public controls, without anatomy."""
    target = np.clip(f.vector(values, len(f.ACTION_NAMES)), LOW, HIGH)
    # Below the surface rim, Studio limits the mouth to the specimen footprint.
    if target[8] < 1.0:
        target[6:8] = np.clip(target[6:8], [-2.8, -3.8], [2.8, 3.8])
    return target


def command_list(command):
    if isinstance(command, (str, os.PathLike)):
        return [os.fspath(command)]
    if not command:
        raise ValueError("Expected a program and its arguments")
    return [os.fspath(s) for s in command]


class LaminotomyEnv(gym.Env):
    """One decision per step. In train and practice, options['index'] is zero-based.

    The final observation has fresh arm data and a black image because Studio
    sends no picture with the terminal message. A new reset is required.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        split="practice",
        *,
        patients=100,
        studio=STUDIO,
        folder=None,
        agent=None,
        exam_command=None,
        render_mode=None,
    ):
        super().__init__()
        if split not in ("train", "practice", "evaluation", "exam"):
            raise ValueError("Unknown split")
        if patients < 1 or render_mode not in (None, "rgb_array"):
            raise ValueError("Invalid draw size or render mode")
        self.split = split
        self.render_mode = render_mode
        self.feedback = split in ("train", "practice")
        self.patients = patients if split == "train" else 10
        self.command = command_list(studio)
        if split == "evaluation":
            if not folder or not agent:
                raise ValueError("Provide a fresh folder and an agent name")
            self.command += [
                "laminotomy",
                "--task",
                f.TASK,
                "--agent",
                agent,
                "--folder",
                os.fspath(folder),
            ]
        elif split == "exam":
            self.command = command_list(exam_command)
        self.action_space = gym.spaces.Box(LOW, HIGH, dtype=np.float64)
        self.observation_space = gym.spaces.Dict(
            {
                f.CAMERA: gym.spaces.Box(0, 255, (360, 360, 3), np.uint8),
                f.STATE: gym.spaces.Box(
                    -np.inf, np.inf, (len(f.STATE_NAMES),), np.float64
                ),
            }
        )
        self.proc = self.work = self.pending = self.last_image = None
        self.exhausted = False
        self.episodes = 0
        self.slot = 0

    def _read(self, *allowed):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Studio closed its stream early. See its stderr.")
        row = json.loads(line)
        if row.get("type") not in allowed:
            raise RuntimeError(f"Unexpected Studio message: {row.get('type')}")
        return row

    def _start(self, options):
        cmd = list(self.command)
        if self.feedback:
            if set(options) - {"index"}:
                raise ValueError("Only index can be chosen for a practice episode")
            i = (
                options["index"]
                if "index" in options
                else int(self.np_random.integers(self.patients))
            )
            if not isinstance(i, (int, np.integer)) or not 0 <= i < self.patients:
                raise ValueError("Index outside this split")
            tag = "d" if self.split == "train" else "p"
            self.work = TemporaryDirectory()
            self.receipt = Path(self.work.name) / "reward.json"
            cmd += [
                "lesson",
                f"{tag}{i + 1:02d}.2",
                "--task",
                f.TASK,
                "--patients",
                str(self.patients),
                "--receipt",
                str(self.receipt),
            ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        head = self._read("hello")
        if (
            head["format"] != FORMAT
            or head["task"] != f.TASK
            or head["hz"] != 10
            or tuple(head["arm"]["channels"]) != f.CHANNELS
            or head["arm"]["rows"] != 50
        ):
            raise ValueError("Expected the l4-laminotomy/2 protocol")
        self.episodes = head["episodes"]
        self.slot = 0
        if not self.episodes or (self.feedback and self.episodes != 1):
            raise RuntimeError("No fresh episodes available")

    def _unpack(self, row):
        if row["episode"] != self.slot:
            raise RuntimeError("Unexpected episode number")
        obs = dict(row["obs"])
        self.pending = row.get("id")
        if row["type"] == "observe":
            self.last_image = rgb(base64.b64decode(obs.pop("rgb_png"), validate=True))
        else:
            self.last_image = np.zeros((360, 360, 3), dtype=np.uint8)
        return {f.CAMERA: self.last_image, f.STATE: f.state(obs)}

    def reset(self, *, seed=None, options=None):
        if not self.feedback:
            if options or seed is not None:
                raise ValueError("The host selects the scored cases")
            if self.exhausted or self.pending is not None:
                raise RuntimeError("Finish each scored case once in order")
        super().reset(seed=seed)
        if self.feedback:
            self.close()
        try:
            if self.proc is None:
                self._start(options or {})
            return self._unpack(self._read("observe")), {}
        except Exception:
            self.close()
            raise

    def step(self, action):
        if self.pending is None:
            raise RuntimeError("Call reset before taking another step")
        line = dict(id=self.pending, **f.reply(bounded(action)))
        try:
            self.proc.stdin.write((json.dumps(line, allow_nan=False) + "\n").encode())
            self.proc.stdin.flush()
            row = self._read("observe", "terminal")
            observation = self._unpack(row)
            if row["type"] == "observe":
                return observation, 0.0, False, False, {}
            self.slot += 1
            reward = 0.0
            if self.slot == self.episodes:
                self._read("complete")
                if self.proc.wait() != 0:
                    raise RuntimeError("Studio failed to finish the session")
                if self.feedback:
                    reward = json.loads(self.receipt.read_text())
                    if reward not in (-1, 0, 1):
                        raise RuntimeError("Invalid reward receipt")
                self.close()
            timeout = row["end"] == "timeout"
            return observation, float(reward), not timeout, timeout, {"end": row["end"]}
        except Exception:
            self.close()
            raise

    def render(self):
        if self.render_mode == "rgb_array" and self.last_image is not None:
            return self.last_image.copy()

    def close(self):
        self.pending = None
        if self.proc is not None:
            if not self.feedback:
                self.exhausted = True
            # communicate with no input sends EOF and drains any frame still
            # being written. Waiting on the child alone can block on a full pipe.
            try:
                self.proc.communicate(timeout=CLOSE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                logging.getLogger(__name__).warning(
                    "Studio did not exit within %g s after EOF. Forced shutdown "
                    "may interrupt other NVIDIA MPS clients.",
                    CLOSE_TIMEOUT_S,
                )
                self.proc.terminate()
                try:
                    self.proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.communicate()
            self.proc = None
        if self.work is not None:
            self.work.cleanup()
            self.work = None
