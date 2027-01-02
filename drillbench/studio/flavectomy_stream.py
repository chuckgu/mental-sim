"""JSON Lines transport for an outside policy on l4-flavectomy.

The world waits for every answer. The policy receives the fields of `Observation` and
nothing else, and from its own process it cannot reach the hidden case.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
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
NOTE = 80  # characters, shown in the replay


@dataclass(frozen=True, slots=True)
class Kit:
    """One version of the task as an outside policy meets it."""

    format: str
    task: str
    make: type
    command: type
    fields: tuple  # of a command, besides its note
    signals: tuple  # of an observation, besides its picture
    camera: dict
    rules: dict
    measure: Callable
    still: Callable
    pack: Callable


ONE = Kit(
    format=FORMAT,
    task=TASK,
    make=Flavectomy,
    command=Command,
    fields=("velocity_mm_s", "close", "water_cm"),
    signals=("time_s", "tip_mm", "force", "jaws", "water_cm"),
    camera=camera(),
    rules=RULES,
    measure=measure,
    still=still,
    pack=pack,
)


def plain(value):
    """Numbers of any kind as JSON has them, without rounding."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value) if isinstance(value, tuple) else value


def answer(line, expected, kit=ONE):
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
        order = "id", *kit.fields
        if v.keys() != set(order):
            missing = set(order) - v.keys()
            extra = v.keys() - set(order)
            details = []
            if missing:
                details.append("missing " + ", ".join(sorted(missing)))
            if extra:
                details.append("unexpected " + ", ".join(map(repr, sorted(extra))))
            raise ValueError(
                ". ".join(details)
                + f". Send {', '.join(order)} (note and look are optional), "
                "or just id and report"
            )
        numbers = [*v["velocity_mm_s"], v["water_cm"]]
        if not all(type(x) in (int, float) for x in numbers):
            raise ValueError("speeds and pressure are numbers")
        said = {k: v[k] for k in kit.fields}
        said["velocity_mm_s"] = tuple(said["velocity_mm_s"])
        return kit.command(**said, note=note), look
    except (TypeError, ValueError, RecursionError) as fault:
        raise ValueError(f"Invalid policy reply for id {expected}: {fault}") from None


def session(
    cases, keep, *, fd, output, timeout=60.0, make=None, on_first=None, kit=ONE
):
    """Play labelled hidden cases with one policy on the other end of the pipe.

    `keep(label, case, body, film, waits)` stores a finished one.
    In a ranked round, charge an attempt on the first parsed reply, including
    a direct report, even if the participant disconnects before the terminal line.
    """
    cases, make = list(cases), make or kit.make
    reader, sent, seq = Reader(fd, timeout), sha256(), 0

    def emit(kind, **fields):
        raw = json.dumps(dict(type=kind, **fields), allow_nan=False).encode() + b"\n"
        if kind in ("observe", "terminal"):
            sent.update(raw)
        output.write(raw)
        output.flush()

    emit(
        "hello",
        format=kit.format,
        task=kit.task,
        episodes=len(cases),
        hz=10,
        timeout_s=timeout,
        plan=asdict(PLAN),
        camera=kit.camera,
        force=dict(channels=CHANNELS, rows=SAMPLES, step_s=0.002),
        instructions={name: asdict(rule) for name, rule in kit.rules.items()},
    )
    for slot, (label, case) in enumerate(cases):
        env = make(case)
        o, seen, stills, waits = env.observe(), [], [], []
        report, look = None, True
        while not env.done and report is None:
            seen.append(env.fingerprint())
            stills.append(kit.still(env))
            drawn = png(o.image[:, :, ::-1]) if look else None
            obs = {k: plain(getattr(o, k)) for k in kit.signals}
            obs["rgb_png"] = drawn
            emit("observe", episode=slot, id=seq, obs=obs)
            asked = perf_counter()
            reply, look = answer(reader.line(), seq, kit)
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
            stills.append(kit.still(env))
        emit("terminal", episode=slot, end=env.end or "report")
        facts = env.result(report) | dict(directives=kit.measure(env.trace))
        body = dict(summary=facts, trace=env.trace, seen=seen)
        keep(label, case, body, kit.pack(env, stills), waits)
    emit(
        "complete",
        episodes=len(cases),
        requests=seq,
        observation_sha256=sent.hexdigest(),
    )
