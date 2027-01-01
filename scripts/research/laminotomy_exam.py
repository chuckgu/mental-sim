"""A round of l4-laminotomy on patients that nobody has seen.

The cases of the evaluation stand in this repository, so a policy can know them by
heart and no ranking can be made of them. For a round an examiner draws new ones
from a key. The seal of the key is published before the round and the key itself
after it. Then everyone can draw the same patients again and see that the key was
not changed for anybody. EXAM.md describes a round from both sides.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from multiprocessing import get_context
import sys

from drillbench.exam import rounds
from drillbench.exam.rounds import (
    luck as luck,
    markdown,
    seal as seal,
    standings as standings,
    worth as worth,
)
from drillbench.studio import laminotomy_four as four
from drillbench.studio import laminotomy_three as three
from drillbench.studio import laminotomy_two as two
from drillbench.studio.laminotomies import TASKS, begin
from drillbench.studio.laminotomy import TASK, Case
from drillbench.studio.wound import Lesion

from . import laminotomy_outside as outside
from . import laminotomy_report as report
from . import laminotomy_study as study
from .laminotomy_film import again

FORMAT = "drillbench.laminotomy-exam/1"
PATIENTS = 18
MOST = 32  # the strut net has as many pieces
TRIES = 200  # orders of one hidden value, of which the most even is taken
# Of the program, as far as a version has them.
REFERENCES = "careful", "follow", "still", "tells", "force", "stop"


def even(low, high):
    return lambda u: round(low + u * (high - low), 3)


def times(low, high):
    """Even in the ratio, for values that span a multiple."""
    return lambda u: round(low * (high / low) ** u, 3)


def among(*levels):
    return lambda u: levels[int(u * len(levels))]


def source(dry):
    """No open vein in this part of the patients, a weak to a strong one in the rest."""
    strength = times(8.3, 49.1)

    def pick(u):
        return study.DRY if u < dry else Lesion(strength((u - dry) / (1.0 - dry)))

    return pick


# What a round draws for each patient, from an even number between 0 and 1. The
# ranges are those of the evaluation, with everything between its levels.
FIRST = dict(
    below=among("ligament", "dura"),
    rise_mm=even(-0.9, 0.9),
    thickness_mm=among(17 / 3, 6.0, 19 / 3),
    lesion=source(1 / 3),
    r_out=times(0.061, 0.463),
    offset_ms=among(*range(10)),
    seed=lambda u: int(u * 2**31),
)
SECOND = dict(FIRST, net=among(*range(MOST)), powder=times(two.FINER, two.COARSER))
WAXED = dict(
    SECOND,
    below=among("ligament"),
    lesion=source(1 / 5),
    along=among(*three.ALONG_MM),
    deep=among(*three.DEPTHS_MM),
    hold_mmhg=times(*three.HOLDS_MMHG),
)
BREATHING = dict(
    SECOND,
    breath_mm=even(0.65, 1.5),
    period_s=even(4.6, 5.5),
    breath_at=even(0.0, 0.999),
    support_n_mm=times(5.0, 9.27),
    lost=among(*four.LOST),
)
RANGES = {
    TASK: (Case, FIRST),
    two.TASK: (two.Case, SECOND),
    three.TASK: (three.Case, WAXED),
    four.TASK: (four.Case, BREATHING),
}


def number(key, *names):
    """From 0 to 1. Follows from the key alone, on every computer."""
    text = "\n".join(map(str, (key, *names)))
    return int.from_bytes(sha256(text.encode()).digest()[:6], "big") / 2**48


def orders(key, names, n):
    """One order of the patients per hidden value, so that no two run together."""
    found = {}
    for name in names:

        def attempt(t):
            drawn = [number(key, name, t, i) for i in range(n)]
            place = {value: k for k, value in enumerate(sorted(drawn))}
            return [2 * place[value] - n + 1 for value in drawn]  # from the middle

        def shared(order):
            pairs = (sum(map(int.__mul__, order, other)) for other in found.values())
            return max(map(abs, pairs), default=0)

        found[name] = min(map(attempt, range(TRIES)), key=shared)
    return found


def patients(task, n, key):
    """The hidden cases of a round. Each range is cut into n parts, all are used."""
    kind, ranges = RANGES[task]
    found = orders(key, ranges, n)
    for i in range(n):
        drawn = {}
        for name, pick in ranges.items():
            part = (found[name][i] + n - 1) // 2
            drawn[name] = pick((part + number(key, name, "within", i)) / n)
        if "along" in drawn:
            drawn["vein_mm"] = drawn.pop("along"), drawn.pop("deep")
        yield f"x{i + 1:02d}{study.TASKS[task]}", kind(**drawn)


def kind(task):
    """The set on the evaluation page."""
    return "exam" + study.TASKS[task].replace(".", "-")


class Round(rounds.Round):
    """Register the four laminotomy versions and connect their two policy protocols."""

    default_task, default_count = two.TASK, PATIENTS
    tasks = {
        task: rounds.Task(
            format=FORMAT,
            maximum=MOST,
            plan=asdict(env.plan),
            kind=kind(task),
            profile=partial(study.profile, task),
            patients=partial(patients, task),
            episode=report.episode,
            summarise=lambda rows, cases: report.summarise(rows),
        )
        for task, env in TASKS.items()
    }

    def admit(self, agent):
        """Starts an episode in which the first answer uses up the patient. There is
        one try, so that nobody can break off where it goes wrong and begin again."""
        names = {id(case): label for label, case in self.cases.items()}

        def start(case):
            env = begin(case)
            step = env.step

            def first(action):
                self.consume(names[id(case)], agent)
                env.step = step
                return step(action)

            env.step = first
            return env

        return start

    def play(self, agent, *, fd, output, **talk):
        """The outside policy meets all patients that it has not begun."""
        outside.named(agent)
        left = self.remaining(agent)
        outside.play(
            self.folder,
            agent,
            self.cases,
            left,
            fd=fd,
            output=output,
            task=self.task,
            make=self.admit(agent),
            tell=lambda label, body, waits: None,
            **talk,
        )

    def compare(self, names=None, workers=2):
        """The policies of the program meet the same patients."""
        version, folder = self.ready(), self.folder
        known = study.policies(self.task) | study.later(self.task)
        names = names or [name for name in REFERENCES if name in known]
        if not known.keys() >= set(names):
            raise ValueError(f"{self.task} has the policies {', '.join(known)}")
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = [
                pool.submit(study.run, folder, label, case, version, names, True)
                for label, case in self.cases.items()
            ]
            for job in as_completed(jobs):
                yield len(job.result())


# Keep the existing entry points bound to the registered task family.
new = Round.new
check = Round.check
drawn = Round.drawn


def hold(args):
    """`./studio exam`. While a policy talks, only messages go to standard output."""
    if args.step == "new":
        notice = new(args.folder, args.task, args.patients, args.word_from)
        print(json.dumps(notice, indent=1))
        print(f"Publish this. Keep {args.folder / 'key.txt'} to yourself.")
    elif args.step == "mix":
        Round(args.folder).mix(args.word)
    elif args.step == "check":
        home = args.folder if args.folder.is_dir() else None
        path = next(home.glob("round.*.json"), home) if home else args.folder
        body = json.loads(path.read_text())
        met = check(body, home)
        for name in args.again:
            label, _, agent = name.partition("-")
            record = study.read(home or path.parent, label, agent, body["profile"])
            again(record, view=lambda env: lambda: None)
            print(f"{name}: the same commands end the same way")
        print(markdown(body["standings"], body["patients"]))
        print(f"{met} meetings. Key, patients, verdicts and ranking fit together.")
        print(f"The seal announced on {body['drawn']} must have been {body['seal']}")
        if body["word"]:
            print(f"{body['word']} must be what this gave: {body['word_from']}")
    else:
        play = Round(args.folder)
        if args.step == "run":
            if not args.agent:
                raise ValueError("Name the policy with --agent")
            fd, output = sys.stdin.fileno(), sys.stdout.buffer
            with redirect_stdout(sys.stderr):
                play.play(args.agent, fd=fd, output=output, **outside.spoken(args))
        elif args.step == "compare":
            for _ in play.compare(args.policy, args.workers):
                pass
            print(markdown(play.ranking(), play.n))
        elif args.step == "rank":
            print(markdown(play.ranking(), play.n))
        else:
            print(play.open())
