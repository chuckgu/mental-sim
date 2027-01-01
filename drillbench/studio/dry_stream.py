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


def _answer(line, expected, first_lens=False, switch=False):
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
        lens = None
        if switch and set(msg) == {"id", "lens"}:
            from .dry_lamina import LENSES, MoveLens

            if msg["lens"] not in LENSES:
                raise ValueError("Choose head or tail")
            return MoveLens(msg["lens"]), None
        if first_lens and "lens" in msg:
            lens = msg.pop("lens")
            if lens not in ("head", "tail"):
                raise ValueError("Choose head or tail")
        if "report" in msg:
            _part(msg, ("id", "report"))
            return dry.Report(**_part(msg["report"], ("outcome", "tissue"))), lens
        _part(msg, ("id", "arm"))
        a = _part({**RIDE, **msg["arm"]}, (*ARM, *RIDE))
        if a["target_mm"] is not None:
            a["target_mm"] = _point(a["target_mm"])
        if any(
            type(a[k]) not in (int, float) for k in ("speed_mm_s", "rpm", "bone_mm")
        ):
            raise ValueError("Expected numbers for speed, rpm and bone motion")
        return four.Motion(**a), lens
    except (RecursionError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid reply for id {expected}: {exc}") from None


def answer(line, expected):
    return _answer(line, expected)[0]


def signals(o):
    return dict(
        time_s=o.time_s,
        tip_mm=o.tip_mm,
        arm=o.arm.tolist(),
        bone_mm=o.bone_mm,
        seen=asdict(o.seen),
    )


def session(cases, *, fd, output, timeout=60.0, make=dry.Dry, lens=None):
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

    plan = asdict(dry.Dry.plan)
    if lens is not None:
        from . import dry_lamina

        # Each specimen comes with its own CT. Do not send the flat
        # 6 mm thickness as a second (and contradictory) estimate.
        del plan["thickness_mm"]
        plan.update(
            thickness_error_mm=dry_lamina.MM,
            angle_error_deg=dry_lamina.DEG,
            lenses=list(dry_lamina.LENSES),
            lens_move_s=dry_lamina.MOVE_LENS_S,
        )
    emit(
        "hello",
        format=FORMAT,
        task=dry.TASK,
        episodes=len(cases),
        hz=10,
        timeout_s=timeout,
        plan=plan,
        arm=dict(channels=four.CHANNELS, rows=SAMPLES, step_s=0.002),
        identify_above_mm2=dry.IDENTIFY_MM2,
        **dry.Dry.tells,
    )
    results = []
    for slot, (name, case) in enumerate(cases):
        env = make(case, fast=True)
        if lens is not None:
            env.choose_lens(lens)
        o = env.observe()
        while not env.done:
            packet = signals(o)
            first = lens is not None and o.time_s == 0.0
            if first:
                packet.update(ct=asdict(case.reading), lens=lens)
            emit("observe", episode=slot, id=seq, obs=packet)
            action, selected = _answer(
                reader.line(),
                seq,
                first_lens=first,
                switch=lens is not None and not first,
            )
            if selected is not None:
                env.choose_lens(selected)
            o = env.step(action)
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
        shaped = args.lamina is not None or args.laminae
        if args.area and (
            not shaped or args.stdio or args.policy not in ("wary", "peek")
        ):
            raise ValueError("--area requires a CT and either wary or peek")
        if shaped:
            from . import dry_lamina as ct
            from scripts.research import dry_shapes

            if args.laminae and args.train is None:
                if args.stdio or args.case or args.lens:
                    raise ValueError("Add --train N to draw from the list")
                print(
                    json.dumps(
                        dict(
                            laminae=sorted(ct.catalog()),
                            source=ct.PRACTICE_SOURCE,
                            license=ct.LICENSE,
                        )
                    ),
                    file=output,
                )
                return
            if not args.stdio and args.policy not in dry_shapes.POLICIES:
                raise ValueError(
                    "CT practice policies: " + ", ".join(dry_shapes.POLICIES)
                )
        elif args.lens is not None or args.policy in ("tilted", "wary", "peek"):
            raise ValueError("Choose --lamina SITE or --train N --laminae")
        cases = patients(args.train, args.case)
        if shaped:
            cases = ct.draw(cases, args.lamina, args.train)
        if args.stdio:
            return session(
                cases,
                fd=sys.stdin.fileno(),
                output=output.buffer,
                timeout=args.timeout,
                make=ct.Lamina if shaped else dry.Dry,
                lens=(args.lens or "tail") if shaped else None,
            )
        for name, case in cases:
            if shaped:
                # A negative CT slope puts the thin end at the tail.
                # Pick per case, before contact, without reading the true plane.
                lens = args.lens
                if lens is None and args.policy in ("wary", "peek"):
                    lens = "head" if case.reading.along_deg < 0 else "tail"
                env = ct.Lamina(case, lens=lens or "tail")
                rule = args.area
                if args.policy in ("wary", "peek") and rule is None:
                    choices = json.loads(
                        (ct.ROOT / "benchmarks/dry-lamina-choice.json").read_text()
                    )
                    rule = choices["choice"][args.policy]
                act = dry_shapes.policy(
                    args.policy, case.reading, rule=rule, lens=env.position
                )
            else:
                env = dry.Dry(case, fast=True)
                act = Policy(args.policy)
            o = env.observe()
            while not env.done:
                o = env.step(act(o))
            row = dict(case=name, policy=args.policy, **env.result())
            if shaped and args.policy in ("wary", "peek"):
                row["area_rule"] = act.floor.rule
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
