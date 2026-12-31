"""The v4 JSON Lines protocol restricted to arm decisions in CPU practice."""

from contextlib import redirect_stdout
from dataclasses import asdict, replace
from hashlib import sha256
import json
import sys

from . import dry, laminotomy_four as four
from .laminotomy import SAMPLES
from .laminotomy_stream import ARM, FORMAT, RIDE, Reader, _part, _point
from .serve import invalid_number, unique_keys


def patients(train=None, labels=None):
    """Only public practice and training draws. Never look up a scored patient."""
    from scripts.research import demos, laminotomy_exam as exam
    from scripts.research import (
        laminotomy_outside as outside,
        laminotomy_study as study,
    )

    if train is None:
        cases = dict(outside.practice(four.TASK))
    else:
        if type(train) is not int or train < 1:
            raise ValueError("Choose a positive training draw size")
        cases = {
            "d" + name[1:]: case
            for name, case in exam.patients(four.TASK, train, demos.KEY)
        }
    if labels is None:
        labels = list(cases) if train else [next(iter(cases))]
    if not labels or len(set(labels)) != len(labels) or set(labels) - cases.keys():
        raise ValueError("Choose distinct p01.4 to p10.4 or d01.4 etc. within --train")
    return [(label, replace(cases[label], lesion=study.DRY)) for label in labels]


def answer(line, expected):
    try:
        msg = json.loads(
            line.decode("utf-8"),
            object_pairs_hook=unique_keys,
            parse_constant=invalid_number,
        )
        if (
            type(msg) is not dict
            or type(msg.get("id")) is not int
            or msg["id"] != expected
        ):
            raise ValueError("Expected the observation id")
        if "report" in msg:
            _part(msg, ("id", "report"))
            return dry.Report(**_part(msg["report"], ("outcome", "tissue")))
        _part(msg, ("id", "arm"))
        a = _part({**RIDE, **msg["arm"]}, (*ARM, *RIDE))
        if a["target_mm"] is not None:
            a["target_mm"] = _point(a["target_mm"])
        if any(
            type(a[k]) not in (int, float) for k in ("speed_mm_s", "rpm", "bone_mm")
        ):
            raise ValueError("Expected numbers for speed, rpm and bone motion")
        return four.Motion(**a)
    except (RecursionError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid reply for id {expected}: {exc}") from None


def signals(o):
    return dict(
        time_s=o.time_s,
        tip_mm=o.tip_mm,
        arm=o.arm.tolist(),
        bone_mm=o.bone_mm,
        seen=asdict(o.seen),
    )


def session(cases, *, fd, output, timeout=60.0, make=dry.Dry):
    reader = Reader(fd, timeout)
    observed = sha256()
    seq = 0

    def emit(kind, **fields):
        data = (
            json.dumps(
                dict(type=kind, **fields), allow_nan=False, separators=(",", ":")
            ).encode()
            + b"\n"
        )
        if kind in ("observe", "terminal"):
            observed.update(data)
        output.write(data)
        output.flush()

    emit(
        "hello",
        format=FORMAT,
        task=dry.TASK,
        episodes=len(cases),
        hz=10,
        timeout_s=timeout,
        plan=asdict(dry.Dry.plan),
        arm=dict(channels=four.CHANNELS, rows=SAMPLES, step_s=0.002),
        identify_above_mm2=dry.IDENTIFY_MM2,
        **dry.Dry.tells,
    )
    results = []
    for slot, (name, case) in enumerate(cases):
        env = make(case, fast=True)
        o = env.observe()
        while not env.done:
            emit("observe", episode=slot, id=seq, obs=signals(o))
            o = env.step(answer(reader.line(), seq))
            seq += 1
        emit("terminal", episode=slot, end=env.end, obs=signals(o))
        results.append(dict(case=name, **env.result()))
    emit(
        "complete",
        episodes=len(cases),
        requests=seq,
        observation_sha256=observed.hexdigest(),
        practice_results=results,
    )


def run(args):
    from scripts.research.dry_policy import Policy

    output = sys.stdout
    # Warp prints its CPU kernel load on first use. Keep stdout as JSON Lines.
    with redirect_stdout(sys.stderr):
        cases = patients(args.train, args.case)
        if args.stdio:
            return session(
                cases, fd=sys.stdin.fileno(), output=output.buffer, timeout=args.timeout
            )
        for name, case in cases:
            env = dry.Dry(case, fast=True)
            act = Policy(args.policy)
            o = env.observe()
            while not env.done:
                o = env.step(act(o))
            row = dict(case=name, policy=args.policy, **env.result())
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
