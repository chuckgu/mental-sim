"""Local JSON Lines transport for an external policy. Runs no client code."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from select import select
from time import monotonic

from .catalog import clean_document, text_field
from .competition import protocol, submission
from .core import Runtime, integer
from .exchange import data
from .observations import png
from .rig import Rig
from .sdk import Bench
from .serve import unique_keys, invalid_number

FORMAT = "drillbench.policy-stream/1"
LIMIT = 1024


class Reader:
    """Bound both the reply size and the elapsed time for a complete line."""

    def __init__(self, fd, timeout):
        if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
            raise ValueError("Choose a finite response timeout in (0, 3600] seconds")
        self.fd = fd
        self.timeout = timeout
        self.buffer = bytearray()

    def line(self):
        deadline = monotonic() + self.timeout
        while True:
            cut = self.buffer.find(b"\n")
            if cut > LIMIT or (cut == -1 and len(self.buffer) > LIMIT):
                raise ValueError("Policy reply too long")
            if cut >= 0:
                msg = bytes(self.buffer[:cut])
                del self.buffer[: cut + 1]
                return msg
            left = deadline - monotonic()
            if left <= 0 or not select([self.fd], [], [], left)[0]:
                raise ValueError(
                    f"Policy reply timeout after {self.timeout:g} s. Send and flush "
                    "one line per observation. Check the deadline in hello. "
                    "In practice, allow more time with --timeout."
                )
            chunk = os.read(self.fd, LIMIT + 1 - len(self.buffer))
            if not chunk:
                raise ValueError("Policy input closed before a full reply")
            self.buffer.extend(chunk)


def reply(line, expected):
    try:
        v = json.loads(
            line.decode("utf-8"),
            object_pairs_hook=unique_keys,
            parse_constant=invalid_number,
        )
        if (
            type(v) is dict
            and v.keys() == {"id", "request"}
            and type(v["id"]) is int
            and v["id"] == expected
            and type(v["request"]) is str
            and v["request"] in Bench.actions
        ):
            return v["request"]
    except (ValueError, RecursionError):
        pass
    raise ValueError(f"Invalid policy reply for id {expected}")


def session(
    *,
    fd,
    output,
    publish,
    runtime: Runtime,
    track=None,
    agent="stream-v1",
    case=None,
    rig=None,
    lag=0,
    rgb_every=0,
    timeout=60.0,
):
    reader = Reader(fd, timeout)
    if not integer(rgb_every, 0, Bench.horizon):
        raise ValueError(f"RGB stride must be an integer from 0 to {Bench.horizon}")
    if (case is None) == (track is None):
        raise ValueError("Choose one track or a single fixture")
    if track:
        if rig is not None or lag != 0:
            raise ValueError("Benchmark inputs are fixed")
        agent = text_field(agent, title=True)
        trials = protocol(track)["trials"]
    else:
        runtime.asset(case)
        trials = [dict(case=case, rig=rig if rig is not None else Rig(), lag=lag)]

    observed = sha256()
    images = 0

    def emit(kind, **fields):
        record = json.dumps(
            dict(type=kind, **fields), allow_nan=False, separators=(",", ":")
        )
        raw = record.encode("utf-8") + b"\n"
        if kind in ("observe", "terminal"):
            observed.update(raw)
        output.write(raw)
        output.flush()

    bench = Bench(engine=runtime)
    emit(
        "hello",
        format=FORMAT,
        episodes=len(trials),
        horizon=bench.horizon,
        actions=list(bench.actions),
        hz=10,
        rgb_every=rgb_every,
        timeout_s=timeout,
        output="submission" if track else "project",
    )
    tapes = []
    seq = 0
    for slot, trial in enumerate(trials):
        obs = bench.reset(trial["case"], trial["rig"], trial["lag"])
        while True:
            if rgb_every and obs["step"] % rgb_every == 0:
                obs["rgb_png"] = png(bench.image()[:, :, ::-1])
                images += 1
            if bench.done:
                emit("terminal", episode=slot, obs=obs)
                break
            emit("observe", id=seq, episode=slot, obs=obs)
            obs = bench.step(reply(reader.line(), seq))
            seq += 1
        tapes.append(bench.requests)
    if track:
        result = submission(track, agent, tapes)
    else:
        result = clean_document(
            dict(project=bench.project(), index=0, compare=0, tick=bench.horizon)
        )
    payload = data(result)
    publish(payload)
    emit(
        "complete",
        episodes=len(trials),
        requests=seq,
        observations=seq + len(trials),
        images=images,
        observation_sha256=observed.hexdigest(),
        sha256=sha256(payload).hexdigest(),
    )
