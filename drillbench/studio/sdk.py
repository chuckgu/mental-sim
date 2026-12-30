"""Policy surface for local, non-clinical action replay.

No callbacks are executed by the Studio HTTP server. A participant runs their
code locally and gives Studio only a JSON list of requests for each trial.
"""

from __future__ import annotations

import csv
import io
import math

from ..atlas.env import ACTIONS, MAX_STEPS
from .competition import protocol, submission
from .core import Runtime, check, tape_tuple
from .rig import Rig, RigWorld


class CSVError(ValueError):
    pass


def read_tape(text):
    try:
        if type(text) is not str or len(text) > 16384:
            raise CSVError()
        reader = csv.reader(io.StringIO(text.removeprefix("\ufeff")), strict=True)
        if next(reader, None) != ["step", "request"]:
            raise CSVError()
        actions = []
        for step, (number, command) in enumerate(reader, 1):
            if number != str(step):
                raise CSVError()
            actions.append(command)
        return list(tape_tuple(actions))
    except (csv.Error, ValueError) as exc:
        raise CSVError(
            "Expected CSV step,request with valid steps 1..105 and one action per step"
        ) from exc


def write_tape(actions):
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["step", "request"])
    writer.writerows(enumerate(tape_tuple(actions), 1))
    return f.getvalue()


def observation(w, lag):
    """Visible state for both policy clients and offline intervention checks."""
    rig = w.rig
    row = w.record()
    obs = dict(
        step=w.k,
        time_s=row["time"],
        done=w.k == MAX_STEPS,
        lag_ms=100 * lag,
        position_mm=w.arm.tip.tolist(),
        commanded_mm=w.target.tolist(),
        axis=w.measured_axis().tolist(),
        force_n=w.force.tolist(),
        peak_n=row["peak_n"],
        spindle=row["rotor"],
        status=row["status"],
        joint_deg=[row[f"q{i}"] for i in range(1, 7)],
        torque_nm=[row[f"tau{i}"] for i in range(1, 7)],
        tool=w.tool,
        applied=w.last,
        queued=w.pending if lag else None,
        planned_plane=float(w.bone.limit + rig.bias),
        bound_mm=rig.uncertainty,
        load_limit_n=rig.load_limit,
        feed_mm_s=rig.feed,
        tool_radius_mm=w._radius(),
        tool_aspect=rig.aspect(w.tool),
    )
    return obs


class Bench:
    """One 10 Hz policy interface. Observations are detached from the solver.

    This in-process Python facade is for trusted local experiments. It is not
    an isolation boundary or proof that a participant ignored privileged state.
    """

    actions = ACTIONS
    horizon = MAX_STEPS

    def __init__(self, *, rgb=False, engine=None):
        self._engine = engine or Runtime()
        self._rgb = bool(rgb)
        self._w = None

    def reset(self, case="005", rig=None, lag=0):
        check(type(lag) is int and lag in (0, 1))
        if rig is None:
            rig = Rig()
        if type(rig) is not Rig:
            rig = Rig.from_json(rig)
        self._w = RigWorld(self._engine.lab, case, rig)
        self._case = case
        self._actions = []
        self._lag = lag
        return self.observe()

    @property
    def done(self):
        return self._w is not None and self._w.k == MAX_STEPS

    @property
    def requests(self):
        return tuple(self._actions)

    def step(self, action):
        if self._w is None or self.done:
            raise RuntimeError("Call reset before stepping")
        self._w.step(action, lag=self._lag, render=False)
        self._actions.append(action)
        return self.observe()

    def observe(self):
        w = self._w
        if w is None:
            raise RuntimeError("Call reset before observing")
        obs = observation(w, self._lag)
        if self._rgb:
            obs["rgb"] = w.observe()
        return obs

    def image(self):
        """Obtain a detached RGB image on demand at the current step."""
        if self._w is None:
            raise RuntimeError("Call reset before requesting an image")
        return self._w.observe()

    def fork(self):
        if self._w is None:
            raise RuntimeError("Call reset first")
        b = Bench(rgb=False, engine=self._engine)
        b.reset(self._case, self._w.rig, self._lag)
        for action in self.requests:
            b.step(action)
        b._rgb = self._rgb
        return b

    def project(self):
        check(self.done)
        return self._engine.record(self._case, self._lag, self._w.rig, self.requests)


def example_policy(obs):
    """Deterministic example for testing the API on the public benchmark."""
    if obs["applied"] == "lift" or obs["queued"] == "lift" or obs["status"] != "ok":
        return "lift"
    speed = obs["feed_mm_s"]
    backlog = {"drill": speed, "fine": 1.0}.get(obs["queued"], 0.0) * 0.1
    c = float(obs["axis"][2])
    r = obs["tool_radius_mm"] * math.sqrt(1 + (obs["tool_aspect"] ** 2 - 1) * c * c)
    gap = obs["commanded_mm"][2] - obs["planned_plane"] - r - backlog * c
    if gap > speed * 0.1 * c + 0.45:
        return "drill"
    if gap > 0.04:
        return "fine"
    return "lift"


def make_entry(key, agent, policy, *, engine=None, rgb=False):
    bench = Bench(engine=engine, rgb=rgb)
    tapes = []
    for trial in protocol(key)["trials"]:
        if callable(getattr(policy, "reset", None)):
            policy.reset()
        obs = bench.reset(trial["case"], trial["rig"], trial["lag"])
        while not bench.done:
            obs = bench.step(policy(obs))
        tapes.append(bench.requests)
    return submission(key, agent, tapes)
