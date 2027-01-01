"""Keyed CPU rounds for the ligament task. Keep its published record format."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from multiprocessing import get_context
import sys
from types import ModuleType

import numpy as np

from drillbench.exam import rounds
from drillbench.studio import flavectomy_stream
from . import flavectomy_report, flavectomy_study
from .flavectomy_outside import NAME


FORMAT = "drillbench.flavectomy-exam/1"
REFERENCES = ("plan", "careful", "pressed")


@dataclass(frozen=True)
class Edition:
    """A version supplies the same draw ranges, record reader and judge as its study."""

    study: ModuleType
    report: ModuleType
    stream: ModuleType
    references: tuple

    def patients(self, n, key):
        """Stratify each coordinate independently, including the logarithmic ones."""
        s = self.study
        material = json.dumps([FORMAT, s.TASK, n, key], separators=(",", ":")).encode()
        rng = np.random.default_rng(int.from_bytes(sha256(material).digest(), "big"))
        # The study leaves every third case untethered. Keep its count, but
        # shuffle the slots so that the participant cannot infer the band by order.
        bands = iter(s.spread(rng, s.BAND, n - n // 3))
        free = set(rng.permutation(n)[: n // 3])
        zero = rng.uniform(-s.ZERO_N, s.ZERO_N, (n, 3)).round(4)
        seeds = rng.integers(2**31, 2**32, n, dtype=np.uint64)
        for i, hidden in enumerate(s.spread(rng, s.HIDDEN, n)):
            band = None if i in free else s.Band(**next(bands))
            yield (
                f"x{i + 1:02d}{s.MARK}",
                s.Case(
                    **hidden,
                    band=band,
                    zero_n=tuple(map(float, zero[i])),
                    seed=int(seeds[i]),
                ),
            )

    def read(self, folder, label, name, profile):
        r = self.study.read(folder, label, name, profile)
        if r is None:
            return None
        if (r["case"], r["policy"], r["summary"]["task"]) != (
            label,
            name,
            self.study.TASK,
        ):
            raise ValueError(f"{label}-{name} belongs to another episode")
        path = folder / f"{label}-{name}.film"
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != r["film"]:
            raise ValueError(f"{label}-{name} has a missing or changed film")
        return r

    def episode(self, record):
        # Include the inputs to the final referee so a reader of the small
        # public file can check each verdict without receiving the trajectory.
        s = record["summary"]
        return self.report.episode(record) | dict(
            end=s["end"], report=s["report"], film=record["film"]
        )

    def rules(self):
        return rounds.Task(
            format=FORMAT,
            maximum=32,
            plan=asdict(self.report.PLAN),
            kind=self.study.TASK.removeprefix("l4-").replace("/", "-exam-"),
            profile=self.study.profile,
            patients=self.patients,
            episode=self.episode,
            summarise=self.report.standing,
            read=self.read,
        )


EDITIONS = {
    flavectomy_study.TASK: Edition(
        flavectomy_study, flavectomy_report, flavectomy_stream, REFERENCES
    )
}


class Round(rounds.Round):
    default_task, default_count = flavectomy_study.TASK, 18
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
    def check(cls, body, folder=None):
        rules = cls.task_for(body["task"])
        if not 2 <= body["patients"] <= rules.maximum:
            raise ValueError("Patient count is outside the announced task limits")
        kit = EDITIONS[body["task"]]
        if body["plan"] != json.loads(json.dumps(rules.plan)):
            raise ValueError("This is not the announced plan")
        for line in body["episodes"]:
            if not NAME.fullmatch(line["policy"]):
                raise ValueError("Invalid policy name")
            if (line["end"] == "report") != (line["report"] is not None):
                raise ValueError("The end reason and report disagree")
            if line["report"] is not None:
                kit.study.Report(**line["report"])
            judged = kit.report.judge(line)
            if line["end"] not in ("report", "time_limit") and not judged["harm"]:
                raise ValueError("Unknown end reason for a completed attempt")
            if any(line[k] != v for k, v in judged.items()):
                raise ValueError(
                    f"{line['case']}-{line['policy']} has a different verdict"
                )
        met = super().check(body, folder)
        if rules.summarise(body["episodes"], body["cases"]) != body["policies"]:
            raise ValueError("The per-policy totals do not match the episodes")
        return met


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
    """A sealed CPU round. Keep stdout reserved for messages during run."""
    if args.orders:
        raise ValueError("The ligament task accepts punch commands, not --orders")
    home = args.folder
    if args.step == "new":
        notice = Round.new(home, args.task, args.patients, args.word_from)
        print(json.dumps(notice, indent=1))
        print(f"Publish notice.json only. Keep {home / 'key.txt'} private.")
    elif args.step == "check":
        if home.is_dir():
            path = next(home.glob("round.*.json"), None)
            if path is None:
                raise ValueError("Open the round before checking it")
        else:
            path, home = home, None
        body = json.loads(path.read_text())
        met = Round.check(body, home)
        for name in args.again:
            again(body, home or path.parent, name)
            print(f"{name}: the same commands reproduce the episode and film")
        print(rounds.markdown(body["standings"], body["patients"]))
        print(f"{met} meetings. Key, patients, verdicts and ranking fit together.")
        print(f"The seal announced on {body['drawn']} must have been {body['seal']}")
        if body["word"]:
            print(f"{body['word']} must be what this gave: {body['word_from']}")
    else:
        play = Round(home)
        if args.step == "run":
            if not args.agent:
                raise ValueError("Name the policy with --agent")
            output = sys.stdout.buffer
            with redirect_stdout(sys.stderr):
                play.play(
                    args.agent,
                    fd=sys.stdin.fileno(),
                    output=output,
                    timeout=60.0 if args.timeout is None else args.timeout,
                )
        elif args.step == "mix":
            play.mix(args.word)
        elif args.step == "open":
            print(play.open())
        else:
            if args.step == "compare":
                for _ in play.compare(args.policy, args.workers):
                    pass
            print(rounds.markdown(play.ranking(), play.n))
