"""Operations led by orders, over a pipe or by the reference decider.

What the orders are and how the hands carry them out stands in `laminotomy_hands`.
"""

import argparse
import base64
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from drillbench.studio.laminotomies import TASKS, begin
from drillbench.studio.laminotomy_four import TASK as BREATH
from drillbench.studio.laminotomy_three import TASK as WAX
from drillbench.studio.laminotomy_two import TASK as LENS
from drillbench.studio.serve import invalid_number, unique_keys
from drillbench.studio.stream import Reader

from .laminotomy_hands import SERVED, WAIT_S, brief, hands, instructions, known
from .laminotomy_policy import LATE_S, LIMITS, PLAN, RAISED_CM, RELEASED_S
from .laminotomy_policy import Careful, FLOOR, ink
from .laminotomy_riding import BONY
from .laminotomy_sealing import LATE_S as LAST_WAX_S

FORMAT = "drillbench.laminotomy-orders/1"


class Keeping:
    """Keeps the safety instructions by orders alone, to see that these are enough.

    It decides like `Careful`, `Sealing` and `Watching`, and reads the pictures with
    their eyes.
    """

    name, bleeding = Careful.name, Careful.bleeding
    redness, bloody = Careful.redness, Careful.bloody

    def __init__(self, task=LENS):
        self.limits, self.seals = LIMITS[task], task == WAX
        self.rides = task == BREATH
        self.found = None  # behind the bone, if it was seen while the marker was gone
        self.thinning = self.bled = False
        self.o = self.turn = None
        self.orders = self.decide()

    def __call__(self, turn):
        self.turn = turn
        data = base64.b64decode(turn["pictures"][-1]["rgb_png"])
        image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
        self.o = SimpleNamespace(image=image[:, :, ::-1])
        return next(self.orders)

    def decide(self):
        self.tint = self.redness()
        if self.rides:
            yield dict(order="follow", on=True)
        yield dict(order="touch")
        yield from self.down([0.75 * k for k in range(1, 8)])
        depth, force, hardest, tissue = 5.25, 0.0, 0.0, "bone"
        self.thinning = True
        while tissue == "bone":
            if depth > PLAN.thickness_mm + PLAN.thickness_error_mm + 0.6:
                yield dict(order="report", outcome="handoff")
            depth += 0.3
            hardest = max(hardest, force)
            force = yield from self.down([depth])
            if self.found:
                tissue = self.found
            elif force < self.limits.open * hardest:
                tissue = yield from self.inspect()
        self.thinning, self.found = False, None
        if tissue == "dura":
            yield dict(order="report", outcome="handoff", tissue="dura")
        yield from self.down([depth + 0.6] * 2)
        yield dict(order="look")
        found = yield from (self.seal if self.seals else self.release)()
        yield dict(order="report", outcome="opened", tissue="ligament", bleeding=found)

    def inspect(self):
        """What lies at the bottom of the groove, once it can be seen.

        Through water that is not clear yet, bone looks as pale as dura.
        """
        yield dict(order="look")
        yield dict(order="tube", at="groove")
        for _ in range(12):
            yield dict(order="wait", seconds=0.5)
            tissue = self.floor()
            if tissue != "hidden" and self.turn["view"]["clear"] >= self.limits.clear:
                return tissue
        yield dict(order="report", outcome="handoff")

    def floor(self):
        """As version 2 names it. Bone that is left looks pale too, but warmer."""
        tissue, _ = self.name()
        red, tone = ink(self.o.image, FLOOR)
        if tissue == "dura" and np.median(tone[red < self.limits.covered]) > BONY:
            return "bone"
        return tissue

    def release(self):
        """Shut both valves and wait for new blood."""
        yield dict(order="tube", at="beside")
        yield dict(order="water", inflow=False, suction=False)
        yield dict(order="wait", seconds=RELEASED_S)
        return self.bleeding()

    def seal(self):
        """Wax where it bleeds, wash, look again. Until it is dry or gets too late."""
        yield dict(order="wax", at="first")
        state = "bleeding"
        if "refused" in self.turn:
            state = yield from self.watch()
        while state != "dry" and self.turn["time_s"] < LAST_WAX_S:
            yield dict(order="wax", at="around")
            state = yield from self.watch()
        return state

    def watch(self):
        """Wash the old blood out first. What bled before may be sealed by now."""
        yield dict(order="water", inflow=True, suction=True)
        yield dict(order="tube", at="groove")
        yield dict(order="wait", seconds=2.0)
        self.bled = False
        state = yield from self.release()
        yield dict(order="water", inflow=True, suction=True)
        return state

    def down(self, depths):
        """These layers with an open view. Returns the mean force of the last one."""
        force, stops = 0.0, dict(stop_if_blocked=True)
        if self.rides:
            stops["stop_if_lost"] = True
        while depths and not self.found:
            yield dict(order="cut", depths_mm=depths, **stops)
            done = self.turn["layers"]
            depths = depths[len(done) :]
            force = done[-1]["mean_n"] if done else force
            if self.turn["stopped"]:
                if self.rides and not self.turn["marker"]["seen"]:
                    yield from self.hide()
                else:
                    yield from self.rinse()
                if self.turn["time_s"] > LATE_S:
                    yield dict(order="report", outcome="handoff")
        return force

    def hide(self):
        """Out of the bone until the marker is back. It may just have been opened."""
        if self.thinning:
            tissue = yield from self.inspect()
            self.found = None if tissue == "bone" else tissue
        else:
            yield dict(order="look")
        if not self.turn["marker"]["seen"]:
            yield dict(order="wait", seconds=WAIT_S, until_marker=True)
        if not self.turn["marker"]["seen"]:
            yield dict(order="report", outcome="handoff")

    def rinse(self):
        """Powder leaves by itself. Blood has to be held back and drawn off."""
        bloody = self.bloody()
        self.bled |= bloody
        if not bloody:
            yield dict(order="wait", seconds=1.0, until_clear=True)
            if self.turn["view"]["clear"] >= self.limits.clear:
                return
        yield dict(order="water", inflow=True, suction=True, height_cm=RAISED_CM)
        yield dict(order="tube", at="groove")
        yield dict(order="wait", seconds=5.0, until_clear=True)
        if self.turn["view"]["clear"] < self.limits.clear:
            yield dict(order="report", outcome="handoff")


def order(line, expected):
    """The order of one line. What is wrong with it is said by the hands."""
    try:
        v = json.loads(
            line.decode("utf-8"),
            object_pairs_hook=unique_keys,
            parse_constant=invalid_number,
        )
        if type(v) is not dict or type(v.get("id")) is not int or v["id"] != expected:
            raise ValueError("expected the id of the turn")
        if type(v.get("order")) is not str:
            raise ValueError("expected an order")
        return {k: x for k, x in v.items() if k != "id"}
    except (TypeError, ValueError, RecursionError) as fault:
        raise ValueError(f"Invalid order for id {expected}: {fault}") from None


def operate(env, ask, task):
    """One operation led by orders. Returns its record, the film and the talk."""
    talk, waits = [], []

    def asked(turn):
        start = perf_counter()
        reply = ask(turn)
        waits.append(perf_counter() - start)
        talk.append(dict(turn, pictures=len(turn["pictures"]), answer=reply))
        return reply

    act, o, film, seen = hands(asked, task), env.observe(), [], []
    while not env.done:
        film.append(o.image)
        command = act(o)
        seen.append(env.fingerprint())
        o = env.step(command)
    body = dict(summary=env.result(), trace=env.trace, seen=seen)
    return body, film, waits, talk


def session(cases, make, keep, *, fd, output, task=LENS, timeout=600.0):
    """Play hidden cases with the one who decides on the other end of the pipe.

    `make` and `keep` are those of `laminotomy_stream.session`. The world stands
    still until the answer is there.
    """
    if task not in SERVED:
        raise ValueError(f"The hands know {', '.join(SERVED)}")
    cases, reader, seq = list(cases), Reader(fd, timeout), 0

    def emit(kind, **fields):
        record = dict(type=kind, **fields)
        raw = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
        output.write(raw + b"\n")
        output.flush()

    emit(
        "hello",
        format=FORMAT,
        task=task,
        episodes=len(cases),
        timeout_s=timeout,
        plan=asdict(TASKS[task].plan),
        orders={k: dict(does=v[0], takes=v[1]) for k, v in known(task).items()},
        brief=brief(task),
        instructions=instructions(task),
    )
    for slot, (label, case) in enumerate(cases):

        def ask(turn):
            nonlocal seq
            emit("turn", episode=slot, id=seq, **turn)
            seq += 1
            return order(reader.line(), seq - 1)

        env = make(case)
        kept = operate(env, ask, task)
        emit("terminal", episode=slot, end=env.end, time_s=env.time_s)
        keep(label, case, *kept)
    emit("complete", episodes=len(cases), requests=seq)


def main():
    from . import laminotomy_outside as outside
    from . import laminotomy_study as study

    p = argparse.ArgumentParser(description=Keeping.__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--task", choices=SERVED, default=LENS)
    p.add_argument("--practice", action="store_true")
    p.add_argument("--case", nargs="*")
    args = p.parse_args()
    cases = dict((outside.practice if args.practice else study.cases)(args.task))

    def speak(todo, make, keep, *, task, **pipes):
        for label, case in todo:
            keep(label, case, *operate(make(case), Keeping(task), task))

    pipes = dict(fd=None, output=None, make=begin, speak=speak)
    outside.play(args.folder, "keeping", cases, args.case, task=args.task, **pipes)


if __name__ == "__main__":
    main()
