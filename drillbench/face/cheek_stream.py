"""JSON Lines transport for an outside policy on cheek-vessels.

The world waits for every answer. The policy receives the fields of `Observation` and
nothing else, and from its own process it cannot reach the hidden patient. Pictures are
little-endian float32 in base64. The first observation has both, and after that they
come when they are asked for, because each takes the computer a while.
"""

from base64 import b64decode, b64encode
from dataclasses import asdict
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from drillbench.studio.serve import invalid_number, unique_keys
from drillbench.studio.stream import Reader

from .cheek_rules import RULES, TRY_J_CM2, WEAK_J_CM2
from .cheek_vessels import COLOURS, PIXEL_MM, PLAN, TASK
from .cheek_vessels import Cheek, Command, Report, Shot, Watched

FORMAT = "drillbench.cheek-stream/1"
NOTE = 80  # characters, shown in the replay
SIGNALS = "time_s", "hand_mm", "ready", "chart", "held", "cold_c", "warm"
SHOT = tuple(asdict(Shot(1.0)))


def packed(picture):
    """A picture as text."""
    return b64encode(picture.astype("<f4").tobytes()).decode()


def number(v):
    return type(v) in (int, float)


def answer(line, expected):
    """The command or the report of one line, and which pictures are wanted next.

    A wrong line raises an error that names the fault.
    """
    try:
        v = json.loads(
            line.decode("utf-8"),
            object_pairs_hook=unique_keys,
            parse_constant=invalid_number,
        )
        if type(v) is not dict or type(v.get("id")) is not int or v["id"] != expected:
            raise ValueError("expected the id of the observation")
        if "report" in v:
            if v.keys() != {"id", "report"}:
                raise ValueError("a report stands alone")
            return Report(v["report"]), ()
        more = dict(velocity_mm_s=[0, 0], shot=None, swap=False, note="")
        more |= dict(look=False, feel=False)
        if unknown := v.keys() - more.keys() - {"id"}:
            raise ValueError(f"no such thing as {', '.join(sorted(unknown))}")
        v = more | v
        if not all(type(v[k]) is bool for k in ("swap", "look", "feel")):
            raise ValueError("swap, look and feel are true or false")
        if type(v["note"]) is not str or len(v["note"]) > NOTE:
            raise ValueError(f"a note has at most {NOTE} characters")
        if type(v["velocity_mm_s"]) is not list or not all(
            number(x) for x in v["velocity_mm_s"]
        ):
            raise ValueError("speeds are numbers")
        shot = v["shot"]
        if shot is not None:
            if type(shot) is not dict or not {"j_cm2"} <= shot.keys() <= set(SHOT):
                raise ValueError(f"a shot has {', '.join(SHOT)}")
            if not all(number(x) for k, x in shot.items() if k != "below_c" or x):
                raise ValueError("the settings of a shot are numbers")
            shot = Shot(**shot)
        said = Command(tuple(v["velocity_mm_s"]), shot, v["swap"], v["note"])
        return said, [k for k, on in (("image", "look"), ("heat", "feel")) if v[on]]
    except (TypeError, ValueError, RecursionError) as fault:
        raise ValueError(f"Invalid policy reply for id {expected}: {fault}") from None


def session(cases, keep, *, fd, output, timeout=60.0, make=Cheek, on_first=None):
    """Play labelled hidden cases with one policy on the other end of the pipe.

    `keep(label, case, body, film, waits)` stores a finished one. The film is made
    afterwards, from the commands. In a ranked round, charge an attempt on the first
    parsed reply. Who hangs up after that, is too late or sends a wrong line has left
    the patient. That is judged and stored like any other end, and then the fault is
    raised.
    """
    cases = list(cases)
    reader, sent, seq = Reader(fd, timeout), sha256(), 0

    def emit(kind, **fields):
        raw = json.dumps(dict(type=kind, **fields), allow_nan=False).encode() + b"\n"
        if kind in ("observe", "terminal"):
            sent.update(raw)
        output.write(raw)
        output.flush()

    side = round(PLAN.size_mm / PIXEL_MM)
    emit(
        "hello",
        format=FORMAT,
        task=TASK,
        episodes=len(cases),
        step_s=0.1,
        timeout_s=timeout,
        plan=asdict(PLAN),
        image=dict(shape=[side, side, len(COLOURS)], nm=COLOURS, pixel_mm=PIXEL_MM),
        heat=dict(shape=[side, side], pixel_mm=PIXEL_MM),
        weak_j_cm2=[TRY_J_CM2, WEAK_J_CM2],
        instructions={name: asdict(rule) for name, rule in RULES.items()},
    )
    for slot, (label, case) in enumerate(cases):
        env = make(case)
        o, album, waits = env.observe(), [], []
        report, wanted, fault = None, ("image", "heat"), None
        while not env.done and report is None:
            seen = Watched(o, album)
            obs = {k: getattr(o, k) for k in SIGNALS}
            obs |= {k: packed(getattr(seen, k)) for k in wanted}
            try:
                emit("observe", episode=slot, id=seq, obs=obs)
                asked = perf_counter()
                reply, wanted = answer(reader.line(), seq)
            except (OSError, ValueError) as error:
                fault = error
                break
            waits.append(perf_counter() - asked)
            if len(waits) == 1 and on_first is not None:
                on_first(label)
            if isinstance(reply, Report):
                report = reply
            else:
                try:
                    o = env.step(reply)
                except ValueError as error:
                    fault = ValueError(f"Refused command for id {seq}: {error}")
                    break
            seq += 1
        if waits:
            body = dict(summary=env.result(report), trace=env.trace, seen=album)
            keep(label, case, body, None, waits)
        if fault:
            raise fault
        emit("terminal", episode=slot, end=env.end or "report")
    emit(
        "complete",
        episodes=len(cases),
        requests=seq,
        observation_sha256=sent.hexdigest(),
    )


def unpacked(text, shape):
    """A picture from its text."""
    return np.frombuffer(b64decode(text), "<f4").reshape(shape)
