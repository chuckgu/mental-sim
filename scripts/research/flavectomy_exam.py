"""Keyed CPU rounds for the ligament task. Keep its published record format."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from multiprocessing import get_context

from drillbench.exam import host, rounds

from .flavectomy_editions import EDITIONS, NAME
from .flavectomy_study import TASK


class Round(host.Round):
    default_task, default_count = TASK, 18
    tasks = {task: edition.rules() for task, edition in EDITIONS.items()}

    def play(self, agent, *, fd, output, timeout=60.0):
        """Receive only the normal policy replies. Never return the verdict here."""
        kit = EDITIONS[self.task]
        if not NAME.fullmatch(agent) or agent in kit.study.policy.policies():
            raise ValueError("Choose a new name of small letters, digits and . _ -")
        left = self.remaining(agent)
        version = self.notice["profile"]

        def keep(label, case, body, film, waits):
            kit.study.record(
                self.folder, label, case, agent, version, body, [agent], film
            )

        kit.stream.session(
            [(label, self.cases[label]) for label in left],
            keep,
            fd=fd,
            output=output,
            timeout=timeout,
            on_first=lambda label: self.consume(label, agent),
        )

    def compare(self, names=None, workers=2):
        """Run policies together per patient to share exactly equal prefixes."""
        kit, profile = EDITIONS[self.task], self.ready()
        known = kit.study.policy.policies()
        names = tuple(dict.fromkeys(names or kit.references))
        if set(names) - known.keys():
            raise ValueError(f"{self.task} has the policies {', '.join(known)}")
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = [
                pool.submit(kit.study.run, self.folder, label, case, profile, names)
                for label, case in self.cases.items()
            ]
            for job in as_completed(jobs):
                yield len(job.result())

    @classmethod
    def judge(cls, task, line):
        kit = EDITIONS[task]
        if line["report"] is not None:
            kit.study.Report(**line["report"])
        return kit.report.judge(line)


def again(body, folder, name):
    """Recompute one recorded course and its film on CPU, without the policy."""
    rules = Round.task_for(body["task"])
    lines = {f"{x['case']}-{x['policy']}": x for x in body["episodes"]}
    if name not in lines:
        raise ValueError(f"No recorded trial named {name}")
    label, _, agent = name.partition("-")
    record = rules.read(folder, label, agent, body["profile"])
    if record is None:
        raise ValueError(f"Replay requires the record and film for {name}")
    if record["hidden"] != body["cases"][label] or rules.episode(record) != lines[name]:
        raise ValueError(f"{name} is not the published episode")
    case = Round.drawn(body, body["key"])[label]
    kit = EDITIONS[body["task"]]
    actions = []
    for row in record["trace"]:
        command = row["command"]
        actions.append(
            kit.stream.Command(
                **dict(command, velocity_mm_s=tuple(command["velocity_mm_s"]))
            )
        )
    if end := record["summary"]["report"]:
        actions.append(kit.study.Report(**end))
    tape = iter(actions)

    def respond(observation):
        action = next(tape, None)
        if action is None:
            raise ValueError(f"{name} ran beyond the stored commands")
        return action

    ((done, pack),) = kit.study.courses(case, {agent: lambda _: respond})
    computed, stills = done[agent]
    if (
        kit.study.digest(computed) != record["checksum"]
        or sha256(pack(stills)).hexdigest() != record["film"]
    ):
        raise ValueError(f"{name} does not replay exactly")


def hold(args):
    """`./studio exam` for the ligament."""
    host.hold(args, Round, again)
