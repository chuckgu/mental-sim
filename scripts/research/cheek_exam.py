"""Sealed rounds of cheek-vessels/1, on one graphics card for all patients.

The patients come from a secret key and a public word, so that nobody has met them
before. The evaluation in CHEEK.md is such a round.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from multiprocessing import get_context

from drillbench.exam import host, rounds
from drillbench.face.cheek import draw
from drillbench.face.cheek_film import film
from drillbench.face.cheek_stream import session
from drillbench.face.cheek_vessels import PLAN, TASK, Report, judge

from . import cheek_policy as policy
from . import cheek_report as report
from . import cheek_study as study

FORMAT = "drillbench.cheek-exam/1"


def patients(n, key):
    """Spread over the same ranges as those of practice."""
    told = json.dumps([FORMAT, TASK, n, key], separators=(",", ":")).encode()
    seed = int.from_bytes(sha256(told).digest(), "big")
    return {f"x{k + 1:02d}{study.MARK}": c for k, c in enumerate(draw(n, seed))}


class Round(host.Round):
    default_task, default_count = TASK, 24
    tasks = {
        TASK: rounds.Task(
            format=FORMAT,
            maximum=64,
            plan=asdict(PLAN),
            kind="cheek-vessels-exam",
            profile=study.profile,
            patients=patients,
            episode=report.episode,
            summarise=lambda lines, cases: report.standing(lines),
        )
    }

    def play(self, agent, *, fd, output, timeout=60.0):
        """An outside policy with every patient that it has not met. It never learns
        what came of them."""
        if not host.NAME.fullmatch(agent) or agent in policy.POLICIES:
            raise ValueError("Choose a new name of small letters, digits and . _ -")
        version = self.ready()

        def keep(label, case, body, film, waits):
            study.record(self.folder, label, case, agent, version, body, [agent])

        session(
            [(label, self.cases[label]) for label in self.remaining(agent)],
            keep,
            fd=fd,
            output=output,
            timeout=timeout,
            make=study.meet,
            on_first=lambda label: self.consume(label, agent),
        )

    def compare(self, names=None, workers=2):
        """Policies of the program, with so many patients at once on the same card."""
        if unknown := set(names or ()) - policy.POLICIES.keys():
            raise ValueError(f"{TASK} has no policy {', '.join(sorted(unknown))}")
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = [
                pool.submit(meeting, self.folder, label, names) for label in self.cases
            ]
            for job in as_completed(jobs):
                yield job.result()

    @classmethod
    def judge(cls, task, line):
        if line["report"] is not None:
            Report(**line["report"])
        return judge(line)


def meeting(folder, label, names):
    """One patient of a round with these policies, in a process of its own."""
    play = Round(folder)
    return study.run(folder, label, play.cases[label], play.ready(), names)


def again(body, folder, name):
    """The stored commands once more. Every picture and the end have to be the same."""
    label, _, agent = name.partition("-")
    record = study.read(folder, label, agent, body["profile"])
    line = {f"{x['case']}-{x['policy']}": x for x in body["episodes"]}.get(name)
    if line is None or record is None:
        raise ValueError(f"No record of {name} in this round")
    if report.episode(record) != line:
        raise ValueError(f"{name} is not the published episode")
    case = Round.drawn(body, body["key"])[label]
    film(record, case)


def hold(args):
    """`./studio exam` for the laser."""
    host.hold(args, Round, again)
