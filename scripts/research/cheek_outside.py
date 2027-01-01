"""Score an outside policy on cheek-vessels/1.

`./studio cheek` calls this. The policy runs in its own process and speaks JSON Lines
over standard input and output. CHEEK.md describes the messages. Finished patients are
kept, so an interrupted run goes on where it stopped. It needs a graphics card.
"""

from contextlib import redirect_stdout
from dataclasses import asdict
import json
import re
import sys

import numpy as np

from drillbench.face.cheek_stream import session
from drillbench.face.cheek_vessels import PLAN, TASK

from . import cheek_policy as policy
from . import cheek_report as report
from . import cheek_study as study

KIND = "cheek-vessels"
NAME = re.compile("[a-z0-9][a-z0-9._-]{0,39}")


def table(folder, agent, cases, version):
    """The published form, for the patients that this policy has finished."""
    found = (study.read(folder, label, agent, version) for label in cases)
    lines = [report.episode(r) for r in found if r]
    return dict(
        task=TASK,
        plan=asdict(PLAN),
        profile=version,
        cases=report.hidden(cases),
        policies=report.standing(lines),
        episodes=lines,
    )


def play(folder, agent, cases, labels=None, *, fd, output, timeout=60.0, make=None):
    """All chosen patients that are still missing. Returns the table so far."""
    if not NAME.fullmatch(agent) or agent in policy.POLICIES:
        raise ValueError("Choose a new name of small letters, digits and . _ -")
    if set(labels or ()) - set(cases):
        raise ValueError(f"Choose from {', '.join(cases)}")
    folder.mkdir(parents=True, exist_ok=True)
    version = study.profile()
    todo = [
        (label, case)
        for label, case in cases.items()
        if label in (labels or cases)
        and study.read(folder, label, agent, version) is None
    ]

    def keep(label, case, body, film, waits):
        study.record(folder, label, case, agent, version, body, [agent], film)
        s, slow = body["summary"], 1e3 * np.percentile(waits, [50, 100])
        ended = "success" if s["success"] else "harm" if s["harm"] else "-"
        print(
            f"{label} {s['verdict']:11s} {s['time_s']:5.1f} s {ended:7s}"
            f" answers {slow[0]:.0f} ms, slowest {slow[1]:.0f} ms",
            file=sys.stderr,
            flush=True,
        )

    session(todo, keep, fd=fd, output=output, timeout=timeout, make=make or study.meet)
    return table(folder, agent, cases, version)


def evaluate(args):
    """The command line. Only messages go to standard output."""
    channel = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        split = "practice" if args.practice else "evaluation"
        cases, fd = study.patients(split), sys.stdin.fileno()
        pipe = dict(fd=fd, output=channel, timeout=args.timeout)
        body = play(args.folder, args.agent, cases, args.case, **pipe)
        kind = KIND + ("-practice" if args.practice else "")
        path = args.folder / f"{args.agent}.{kind}.json"
        path.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
        for name, c in body["policies"].items():
            counts = f"{c['success']} closed, {c['harm']} harmed of {c['episodes']}"
            print(f"{name}: {counts}, score {c['score']:.2f}")
