"""Run one repeatable training or practice patient on the normal Studio stream.

The learner gets one scalar from a separate local file once simulation ends.
The scored and ranked entry points cannot select this path.
"""

from contextlib import redirect_stdout
import json
import sys

from drillbench.studio.laminotomies import begin
from drillbench.studio.laminotomy_stream import session

from .demos import training
from .laminotomy_outside import practice


def select(task, label, patients):
    if label.startswith("d"):
        allowed = training(task, patients)
    else:
        allowed = dict(practice(task))
    if label not in allowed:
        raise ValueError(
            "Rewards are available only on demonstration and practice patients"
        )
    return allowed[label]


def reward(summary):
    return int(summary["success"]) - int(summary["harm"])


def play(args, fd, output, *, make=begin):
    case = select(args.task, args.case, args.patients)
    if args.receipt.exists():
        raise FileExistsError(args.receipt)

    def keep(label, case, body, film, waits):
        with args.receipt.open("x") as dest:
            json.dump(reward(body["summary"]), dest)

    session(
        [(args.case, case)],
        make,
        keep,
        task=args.task,
        fd=fd,
        output=output,
        timeout=args.timeout,
    )


def run(args):
    stream = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        play(args, sys.stdin.fileno(), stream)
