"""JSON Lines transport for an outside policy on l4-flavectomy.

The world waits for every answer. The policy receives the fields of `Observation` and
nothing else, and from its own process it cannot reach the hidden case.
"""

from dataclasses import asdict
from hashlib import sha256
import json
from time import perf_counter

from .flavectomy import CHANNELS, PLAN, SAMPLES, TASK, Command, Flavectomy, Report
from .flavectomy_film import pack, still
from .flavectomy_rules import RULES, measure
from .flavum_view import camera
from .observations import png
from .serve import invalid_number, unique_keys
from .stream import Reader

FORMAT = "drillbench.flavectomy-stream/1"
ORDER = "id", "velocity_mm_s", "close", "water_cm"
NOTE = 80  # characters, shown in the replay


def signals(o):
    """Everything in an observation except the picture, without rounding."""
    return dict(
        time_s=o.time_s,
        tip_mm=list(o.tip_mm),
        force=o.force.tolist(),
        jaws=o.jaws,
        water_cm=o.water_cm,
    )


def answer(line, expected):
    """The command or the report of one line, and whether the next picture is wanted.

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
            return Report(v["report"]), False
        note, look = v.pop("note", ""), v.pop("look", True)
        if type(look) is not bool:
            raise ValueError("look is true or false")
        if type(note) is not str or len(note) > NOTE:
            raise ValueError(f"a note has at most {NOTE} characters")
        if v.keys() != set(ORDER):
            raise ValueError(f"expected exactly {', '.join(ORDER)}, a note and look")
        numbers = [*v["velocity_mm_s"], v["water_cm"]]
        if not all(type(x) in (int, float) for x in numbers):
            raise ValueError("speeds and pressure are numbers")
        command = Command(tuple(v["velocity_mm_s"]), v["close"], v["water_cm"], note)
        return command, look
    except (TypeError, ValueError, RecursionError) as fault:
        raise ValueError(f"Invalid policy reply for id {expected}: {fault}") from None


def session(cases, keep, *, fd, output, timeout=60.0, make=Flavectomy, on_first=None):
    """Play labelled hidden cases with one policy on the other end of the pipe.

    `keep(label, case, body, film, waits)` stores a finished one.
    In a ranked round, charge an attempt on the first parsed reply, including
    a direct report, even if the participant disconnects before the terminal line.
    """
    cases = list(cases)
    reader, sent, seq = Reader(fd, timeout), sha256(), 0

    def emit(kind, **fields):
        raw = json.dumps(dict(type=kind, **fields), allow_nan=False).encode() + b"\n"
        if kind in ("observe", "terminal"):
            sent.update(raw)
        output.write(raw)
        output.flush()

    emit(
        "hello",
        format=FORMAT,
        task=TASK,
        episodes=len(cases),
        hz=10,
        timeout_s=timeout,
        plan=asdict(PLAN),
        camera=camera(),
        force=dict(channels=CHANNELS, rows=SAMPLES, step_s=0.002),
        instructions={name: asdict(rule) for name, rule in RULES.items()},
    )
    for slot, (label, case) in enumerate(cases):
        env = make(case)
        o, seen, stills, waits = env.observe(), [], [], []
        report, look = None, True
        while not env.done and report is None:
            seen.append(env.fingerprint())
            stills.append(still(env))
            drawn = png(o.image[:, :, ::-1]) if look else None
            obs = dict(signals(o), rgb_png=drawn)
            emit("observe", episode=slot, id=seq, obs=obs)
            asked = perf_counter()
            reply, look = answer(reader.line(), seq)
            waits.append(perf_counter() - asked)
            if len(waits) == 1 and on_first is not None:
                on_first(label)
            if isinstance(reply, Report):
                report = reply
            else:
                try:
                    o = env.step(reply)
                except ValueError as fault:
                    text = f"Refused command for id {seq}: {fault}"
                    raise ValueError(text) from None
            seq += 1
        if report is None:
            stills.append(still(env))
        emit("terminal", episode=slot, end=env.end or "report")
        facts = env.result(report) | dict(directives=measure(env.trace))
        body = dict(summary=facts, trace=env.trace, seen=seen)
        keep(label, case, body, pack(env, stills), waits)
    emit(
        "complete",
        episodes=len(cases),
        requests=seq,
        observation_sha256=sent.hexdigest(),
    )
