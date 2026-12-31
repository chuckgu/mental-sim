"""JSON Lines transport for an outside policy on l4-laminotomy.

Runs no client code. The world waits for every answer. The policy receives the
fields of `Observation` and nothing else, and from its own process it cannot
reach the hidden case.
"""

from dataclasses import asdict
from hashlib import sha256
import json
from time import perf_counter

from ..scope.material import CAM
from ..scope.optics import FOCAL, K, SIZE
from .eye import WIDTH
from .lamina import TOP
from .laminotomies import TASKS
from .laminotomy import SAMPLES, TASK, Command, Report
from .laminotomy_four import TASK as BREATHING
from .laminotomy_four import Motion as RidingMotion
from .laminotomy_three import TASK as WAXED
from .laminotomy_three import Command as WaxCommand
from .live import Motion
from .observations import png
from .occult import Control
from .serve import invalid_number, unique_keys
from .stream import Reader

FORMAT = "drillbench.laminotomy-stream/1"
ARM = ("target_mm", "speed_mm_s", "rpm")
WATER = ("mouth_mm", "height_cm", "valve", "vacuum_mmhg", "irrigation")
REPORT = ("outcome", "tissue", "bleeding")
RIDE = dict(follow=False, bone_mm=0.0)  # more for the arm if the bone moves
NOTE = 80  # characters, shown in the replay
# Specimen point p to pixel: q = axes (p - origin), u = focal q_xy / max(1, q_z),
# m = 1, then five times m = 1 / (1 + k |u|^2 / (size / 2)^2 m^2),
# pixel = u m + (size - 1) / 2.
CAMERA = dict(
    origin_mm=(CAM.origin - TOP).tolist(),
    axes=CAM.axes.tolist(),
    focal_px=FOCAL * WIDTH / SIZE,
    k=K,
    size_px=WIDTH,
)


def signals(o):
    """Everything in an observation except the picture, without rounding."""
    more = {k: getattr(o, k) for k in ("coated", "bone_mm") if hasattr(o, k)}
    return dict(
        time_s=o.time_s,
        tip_mm=list(o.tip_mm),
        arm=o.arm.tolist(),
        mouth_mm=list(o.mouth_mm),
        height_cm=o.height_cm,
        irrigation=o.irrigation,
        valve=o.valve,
        vacuum_mmhg=o.vacuum_mmhg,
        **more,
    )


def _part(value, names):
    if type(value) is not dict or value.keys() != set(names):
        raise ValueError(f"expected exactly {', '.join(names)}")
    return value


def _point(value):
    if type(value) is not list or not all(type(v) in (int, float) for v in value):
        raise ValueError("expected a list of three numbers in mm")
    return tuple(map(float, value))


def answer(line, expected, task=TASK):
    """The command or the report of one line, or an error that names the fault."""
    try:
        v = json.loads(
            line.decode("utf-8"),
            object_pairs_hook=unique_keys,
            parse_constant=invalid_number,
        )
        if type(v) is not dict or type(v.get("id")) is not int or v["id"] != expected:
            raise ValueError("expected the id of the observation")
        if "report" in v:
            _part(v, ("id", "report"))
            return Report(**_part(v["report"], REPORT))
        note = v.setdefault("note", "")
        wax = dict(wax=v.pop("wax", False)) if task == WAXED else {}
        _part(v, ("id", "arm", "water", "note"))
        if type(note) is not str or len(note) > NOTE:
            raise ValueError(f"a note has at most {NOTE} characters")
        arm, water = v["arm"], dict(_part(v["water"], WATER))
        ride = RIDE if task == BREATHING else {}
        arm = dict(_part({**ride, **arm} if type(arm) is dict else arm, (*ARM, *ride)))
        if arm["target_mm"] is not None:
            arm["target_mm"] = _point(arm["target_mm"])
        water["mouth_mm"] = _point(water["mouth_mm"])
        kind = WaxCommand if wax else Command
        moves = RidingMotion if ride else Motion
        return kind(moves(**arm), Control(**water), note, **wax)
    except (TypeError, ValueError, RecursionError) as fault:
        raise ValueError(f"Invalid policy reply for id {expected}: {fault}") from None


def session(cases, make, keep, *, fd, output, task=TASK, timeout=60.0):
    """Play labelled hidden cases with one policy on the other end of the pipe.

    `make(case)` starts an episode and `keep(label, case, body, film)` stores a
    finished one. The body has the form of the reference records.
    """
    cases = list(cases)
    reader = Reader(fd, timeout)
    observed = sha256()
    seq = 0

    def emit(kind, **fields):
        record = dict(type=kind, **fields)
        raw = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
        if kind in ("observe", "terminal"):
            observed.update(raw + b"\n")
        output.write(raw + b"\n")
        output.flush()

    start, rules = asdict(Control()), TASKS[task]
    emit(
        "hello",
        format=FORMAT,
        task=task,
        episodes=len(cases),
        hz=10,
        timeout_s=timeout,
        plan=asdict(rules.plan),
        camera=CAMERA,
        arm=dict(channels=rules.channels, rows=SAMPLES, step_s=0.002),
        water={k: start[k] for k in WATER},
        **rules.tells,
    )
    for slot, (label, case) in enumerate(cases):
        env = make(case)
        o, film, seen, waits = env.observe(), [], [], []
        while not env.done:
            film.append(o.image)
            picture = png(o.image[:, :, ::-1])
            emit("observe", episode=slot, id=seq, obs=dict(signals(o), rgb_png=picture))
            asked = perf_counter()
            reply = answer(reader.line(), seq, task)
            waits.append(perf_counter() - asked)
            seen.append(env.fingerprint())
            try:
                o = env.step(reply)
            except ValueError as fault:
                text = f"Refused command for id {seq}: {fault}"
                raise ValueError(text) from None
            seq += 1
        emit("terminal", episode=slot, end=env.end, obs=signals(o))
        body = dict(summary=env.result(), trace=env.trace, seen=seen)
        keep(label, case, body, film, waits)
    emit(
        "complete",
        episodes=len(cases),
        requests=seq,
        observation_sha256=observed.hexdigest(),
    )
