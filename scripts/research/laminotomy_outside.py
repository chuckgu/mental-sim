"""Score an outside policy on l4-laminotomy.

`./studio laminotomy` calls this. The policy runs in its own process and speaks
JSON Lines over standard input and output. LAMINOTOMY.md describes the messages.
With `--orders` it only decides, and ORDERS.md describes them. Finished cases are
kept, so an interrupted run goes on where it stopped.
"""

from contextlib import redirect_stdout
from dataclasses import asdict
import json
import re
import sys

import numpy as np

from drillbench.studio import laminotomy_four as four
from drillbench.studio import laminotomy_three as three
from drillbench.studio import laminotomy_two as two
from drillbench.studio.laminotomies import TASKS, begin
from drillbench.studio.laminotomy import TASK, Case
from drillbench.studio.laminotomy_stream import session
from drillbench.studio.wound import Lesion

from . import laminotomy_orders as orders
from . import laminotomy_report as report
from . import laminotomy_study as study

NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,39}")
# Away from the levels of the evaluation. The limits of the reference policies
# come from these ten. Tissue, thickness in 1/3 mm, rise, source, portal, phase.
PRACTICE = (
    ("ligament", 17, 0.6, Lesion(18.0), 0.09, 1),
    ("dura", 18, -0.6, Lesion(38.0), 0.25, 4),
    ("ligament", 19, -0.3, Lesion(38.0), 0.09, 7),
    ("dura", 17, 0.3, Lesion(18.0), 0.25, 1),
    ("ligament", 18, 0.6, study.DRY, 0.25, 7),
    ("dura", 19, -0.6, study.DRY, 0.09, 4),
    ("ligament", 17, -0.3, study.DRY, 0.25, 4),
    ("dura", 18, 0.3, study.DRY, 0.09, 1),
    ("ligament", 18, 0.3, Lesion(49.1), 0.09, 4),
    ("ligament", 17, -0.6, Lesion(8.3), 0.4, 7),
)
POWDER = (2.0, 1.0, 0.5, 1.0, 0.5, 2.0, 0.5, 2.0, 0.5, 1.0)  # from version 2 on
NETS = 20  # to 29, pieces of the strut net for practice
# Version 3 only. Where the vein lies in 1/3 mm steps, and what a film holds.
VEINS = (
    *((0, 9, 70.0), (2, 8, 120.0), (4, 10, 110.0), (-2, 7, 60.0), (1, 9, 130.0)),
    *((3, 11, 80.0), (-1, 8, 100.0), (5, 6, 140.0), (0, 9, 60.0), (-3, 10, 120.0)),
)
# Version 4 only. Size of the breath, period, where in it the robot begins, what
# holds the bone, and when the marker gets lost. They reach a little further than
# the levels of the evaluation.
BREATHS = (
    *((0.5, 4.8, 0.05, 7.0, "never"), (1.3, 5.3, 0.80, 4.0, "thin")),
    *((1.3, 4.8, 0.55, 11.0, "open"), (0.5, 5.3, 0.30, 11.0, "thin")),
    *((0.9, 4.8, 0.05, 7.0, "open"), (0.9, 5.3, 0.80, 7.0, "never")),
    *((0.5, 4.8, 0.55, 11.0, "never"), (1.7, 5.3, 0.30, 4.0, "open")),
    *((1.7, 4.8, 0.05, 4.0, "thin"), (0.9, 5.3, 0.80, 7.0, "never")),
)


def practice(task=TASK):
    for i, (below, cells, rise, lesion, r_out, offset) in enumerate(PRACTICE, 1):
        case = rise, cells / 3, below, lesion, r_out, offset, 100 + i
        label = f"p{i:02d}{study.TASKS[task]}"
        more = dict(net=NETS + i - 1, powder=POWDER[i - 1])
        if task == three.TASK:
            along, deep, hold = VEINS[i - 1]
            vein = along / 3, -(2 * deep + 1) / 6
            yield label, three.Case(*case, **more, vein_mm=vein, hold_mmhg=hold)
        elif task == two.TASK:
            yield label, two.Case(*case, **more)
        elif task == four.TASK:
            names = "breath_mm", "period_s", "breath_at", "support_n_mm", "lost"
            more |= zip(names, BREATHS[i - 1], strict=True)
            yield label, four.Case(*case, **more)
        else:
            yield label, Case(*case)


def named(text):
    if not NAME.fullmatch(text):
        raise ValueError(
            "--agent needs 1 to 40 lowercase letters, digits, . _ or -. "
            "Start with a letter or digit, e.g. lab-v1."
        )
    if text in study.everyone():
        raise ValueError(
            f"{text} is a reference policy. Choose another --agent, e.g. lab-v1."
        )
    return text


def table(folder, agent, cases, version):
    """The published form, for the cases that this policy has finished."""
    found = (study.read(folder, label, agent, version) for label in cases)
    lines = [report.episode(r) for r in found if r]
    return dict(
        task=version["task"],
        plan=asdict(TASKS[version["task"]].plan),
        profile=version,
        cases={label: asdict(case) for label, case in cases.items()},
        policies=report.summarise(lines),
        episodes=lines,
    )


def tell(label, body, waits):
    """How a case ended, for the one who runs the simulator."""
    s = body["summary"]
    slow = np.percentile(waits, [50, 100]) * 1000.0
    print(
        f"{label} {s['verdict']:16s} {s['time_s']:5.1f} s"
        f" open {s['opened_mm2']:4.1f} mm2"
        f" {'success' if s['success'] else 'harm' if s['harm'] else '-':7s}"
        f" answers {slow[0]:.0f} ms, slowest {slow[1]:.0f} ms",
        file=sys.stderr,
        flush=True,
    )


def play(
    folder,
    agent,
    cases,
    labels=None,
    *,
    fd,
    output,
    task=TASK,
    timeout=60.0,
    make=begin,
    tell=tell,
    speak=session,
):
    """All chosen cases that are still missing. Returns the table so far."""
    named(agent)
    folder.mkdir(parents=True, exist_ok=True)
    version = study.profile(task)
    if set(labels or ()) - set(cases):
        raise ValueError(
            f"Check --case for {task} and the selected split. Choose from {', '.join(cases)}"
        )
    todo = [
        (n, c)
        for n, c in cases.items()
        if n in (labels or cases) and study.read(folder, n, agent, version) is None
    ]

    if not todo:
        print(
            f"No new cases for {agent}. Reusing completed records. "
            "For a revised practice policy use a fresh --agent.",
            file=sys.stderr,
        )

    def keep(label, case, body, film, waits, talk=None):
        reel = f"{label}-{agent}.zip"
        study.develop(folder / reel, film)
        if talk is not None:
            path = folder / f"{label}-{agent}.orders"
            path.write_text(json.dumps(talk, indent=1, allow_nan=False) + "\n")
        study.record(folder, label, case, agent, version, body, [agent], reel)
        tell(label, body, waits)

    speak(todo, make, keep, fd=fd, output=output, task=task, timeout=timeout)
    return table(folder, agent, cases, version)


def spoken(args):
    """Which messages are exchanged, and how long an answer may take."""
    talk, patience = (orders.session, 600.0) if args.orders else (session, 60.0)
    return dict(speak=talk, timeout=args.timeout or patience)


def evaluate(args):
    """The command line. Only messages go to standard output."""
    channel = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        body = play(
            args.folder,
            args.agent,
            dict((practice if args.practice else study.cases)(args.task)),
            args.case,
            fd=sys.stdin.fileno(),
            output=channel,
            task=args.task,
            **spoken(args),
        )
        kind = "practice" if args.practice else "evaluation"
        kind += study.TASKS[args.task].replace(".", "-")
        path = args.folder / f"{args.agent}.{kind}.json"
        path.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
        print(report.markdown(body["policies"]))
