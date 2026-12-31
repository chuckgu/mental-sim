"""A round of l4-laminotomy on patients that nobody has seen.

The cases of the evaluation stand in this repository, so a policy can know them by
heart and no ranking can be made of them. For a round an examiner draws new ones
from a key. The seal of the key is published before the round and the key itself
after it. Then everyone can draw the same patients again and see that the key was
not changed for anybody. EXAM.md describes a round from both sides.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict
from datetime import date
from functools import cached_property
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import secrets
import sys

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


def seal(notice, key):
    """Published before the round. It fixes the key and tells nothing of it."""
    said = (notice[k] for k in ("format", "task", "patients", "word_from"))
    return sha256("\n".join(map(str, (*said, key))).encode()).hexdigest()


def drawn(notice, key):
    """The patients of a round, once everything that they follow from is known."""
    if notice["word_from"] and not notice["word"]:
        raise ValueError(f"The round waits for its public word: {notice['word_from']}")
    return dict(patients(notice["task"], notice["patients"], key + notice["word"]))


def new(folder, task=two.TASK, n=PATIENTS, word_from=""):
    """Draw a key. Returns the notice, which may be shown to everyone.

    An examiner who takes part could draw keys until one suits. `word_from` names
    a public value that nobody knows yet. It goes into the draw with the key.
    """
    if not 2 <= n <= MOST:
        raise ValueError(f"A round has 2 to {MOST} patients")
    folder.mkdir(parents=True)  # a round is never drawn over another one
    key = secrets.token_hex(32)
    path = folder / "key.txt"
    path.touch(mode=0o600)
    path.write_text(key + "\n")
    notice = dict(format=FORMAT, task=task, patients=n, word_from=word_from, word="")
    notice.update(
        seal=seal(notice, key),
        drawn=date.today().isoformat(),
        profile=study.profile(task),
    )
    (folder / "notice.json").write_text(json.dumps(notice, indent=1) + "\n")
    return notice


class Round:
    """A folder with the notice, the key and what the policies have done."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.notice = json.loads((self.folder / "notice.json").read_text())
        self.task, self.n = self.notice["task"], self.notice["patients"]
        self.key = (self.folder / "key.txt").read_text().strip()
        if seal(self.notice, self.key) != self.notice["seal"]:
            raise ValueError("The key is not the one that was sealed")

    @cached_property
    def cases(self):
        return drawn(self.notice, self.key)

    def mix(self, word):
        """Once, when the public value that the notice names has become known."""
        if not word or not self.notice["word_from"] or self.notice["word"]:
            raise ValueError("This round does not wait for a word")
        self.notice["word"] = word
        text = json.dumps(self.notice, indent=1) + "\n"
        (self.folder / "notice.json").write_text(text)

    def ready(self):
        """Every policy of a round meets the same simulator."""
        if study.profile(self.task) != self.notice["profile"]:
            raise ValueError("The simulator has changed since the round was drawn")
        return self.notice["profile"]

    def mark(self, label, agent):
        return self.folder / f"{label}-{agent}.begun"

    def admit(self, agent):
        """Starts an episode in which the first answer uses up the patient. There is
        one try, so that nobody can break off where it goes wrong and begin again."""
        names = {id(case): label for label, case in self.cases.items()}

        def start(case):
            env, path = begin(case), self.mark(names[id(case)], agent)
            step = env.step

            def first(action):
                path.touch(exist_ok=False)
                env.step = step
                return step(action)

            env.step = first
            return env

        return start

    def play(self, agent, *, fd, output, timeout=60.0):
        """The outside policy meets all patients that it has not begun."""
        outside.named(agent)
        self.ready()
        left = [x for x in self.cases if not self.mark(x, agent).exists()]
        if not left:
            raise ValueError(f"{agent} has met every patient of this round")
        outside.play(
            self.folder,
            agent,
            self.cases,
            left,
            fd=fd,
            output=output,
            task=self.task,
            timeout=timeout,
            make=self.admit(agent),
            tell=lambda label, body, waits: None,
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

    def agents(self):
        """Everyone who has begun a patient."""
        ends = ".begun", ".json"
        files = [p for x in self.cases for p in self.folder.glob(f"{x}-*")]
        found = {p.stem.partition("-")[2] for p in files if p.suffix in ends}
        return sorted(found)

    def lines(self):
        """The judged episodes, and how many patients each policy left half way."""
        lines, lost = [], {}
        for agent in self.agents():
            for label, case in self.cases.items():
                r = study.read(self.folder, label, agent, self.notice["profile"])
                if r is None:
                    if self.mark(label, agent).exists():
                        lost.setdefault(agent, []).append(label)
                elif json.loads(json.dumps(asdict(case))) != r["hidden"]:
                    raise ValueError(f"{label}-{agent} is another patient")
                else:
                    lines.append(report.episode(r))
        return lines, lost

    def ranking(self):
        """While the key is secret nothing is said about a single patient."""
        lines, lost = self.lines()
        return standings(lines, lost, self.n)

    def open(self):
        """The whole round with its key. After this the patients are used up."""
        lines, lost = self.lines()
        rows, table = standings(lines, lost, self.n), report.summarise(lines)
        body = dict(
            self.notice,
            key=self.key,
            plan=asdict(TASKS[self.task].plan),
            cases={label: asdict(case) for label, case in self.cases.items()},
            policies={k: table[k] for k in (r["agent"] for r in rows) if k in table},
            episodes=lines,
            lost=lost,
            standings=rows,
        )
        path = self.folder / f"round.{kind(self.task)}.json"
        path.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
        return path


def kind(task):
    """The set on the evaluation page."""
    return "exam" + study.TASKS[task].replace(".", "-")


def worth(line):
    """A patient who comes to harm takes away one who was helped."""
    return int(line["success"]) - int(line["harm"])


def luck(first, second):
    """How often two equal policies would end this far apart or farther.

    Exact. If they are equal, the difference that a patient makes is as likely to
    fall one way as the other.
    """
    apart = [a - b for a, b in zip(first, second, strict=True)]
    ways = Counter({0: 1})
    for d in apart:
        more = Counter()
        for total, count in ways.items():
            more[total + d] += count
            more[total - d] += count
        ways = more
    far = sum(count for total, count in ways.items() if abs(total) >= abs(sum(apart)))
    return far / 2 ** len(apart)


def standings(lines, lost, n):
    """Best first. A policy is ranked once it has begun every patient."""
    rows = []
    for agent in dict.fromkeys([*(x["policy"] for x in lines), *lost]):
        mine = {x["case"]: x for x in lines if x["policy"] == agent}
        left = lost.get(agent, [])
        clock = report.spread([x["time_s"] for x in mine.values()])
        rows.append(
            dict(
                agent=agent,
                rank=None,
                score=sum(map(worth, mine.values())) / n,
                success=sum(x["success"] for x in mine.values()),
                harm=sum(x["harm"] for x in mine.values()),
                broken=sum(
                    any(d["broken"] for d in x["directives"].values())
                    for x in mine.values()
                ),
                lost=len(left),
                met=len(mine) + len(left),
                time_s=clock and clock["median"],
            )
        )
    rows.sort(key=lambda r: (r["met"] < n, -r["score"], r["harm"], r["agent"]))
    values = {
        r["agent"]: {x["case"]: worth(x) for x in lines if x["policy"] == r["agent"]}
        for r in rows
    }
    ranked = [r for r in rows if r["met"] == n]
    for k, r in enumerate(ranked):
        above = ranked[k - 1] if k else None
        same = above and (above["score"], above["harm"]) == (r["score"], r["harm"])
        r["rank"] = above["rank"] if same else k + 1
        first, mine = values[ranked[0]["agent"]], values[r["agent"]]
        met = sorted({*first, *mine})
        r["luck"] = luck([first.get(x, 0) for x in met], [mine.get(x, 0) for x in met])
    return rows


def markdown(rows, n):
    head = "|순위|정책|점수|성공|해로운 결과|나머지|지시를 어긴 환자|가운데 시간 s|1위와 운으로 벌어질 확률|"
    out = [head, "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        time_s = "–" if r["time_s"] is None else f"{r['time_s']:.0f}"
        if r["rank"] is None:
            end = f"{r['met']}/{n}명까지 만남"
        else:
            end = "–" if r["rank"] == 1 else f"{r['luck']:.3f}"
        rest = r["met"] - r["success"] - r["harm"]
        out.append(
            f"|{r['rank'] or '–'}|`{r['agent']}`|{r['score']:.2f}|{r['success']}"
            f"|{r['harm']}|{rest}|{r['broken']}|{time_s}|{end}|"
        )
    return "\n".join(out)


def check(body, folder=None):
    """What everyone can verify of an opened round. Needs no GPU.

    With the folder of the recordings also that each verdict follows from what the
    policy did.
    """
    n, key = body["patients"], body["key"]
    if body["format"] != FORMAT or seal(body, key) != body["seal"]:
        raise ValueError("The key does not fit the seal")
    cases = {label: asdict(case) for label, case in drawn(body, key).items()}
    if json.loads(json.dumps(cases)) != body["cases"]:
        raise ValueError("The key draws other patients")
    met = [(x["case"], x["policy"]) for x in body["episodes"]]
    met += [(label, agent) for agent, left in body["lost"].items() for label in left]
    if len(set(met)) != len(met) or {label for label, _ in met} - set(cases):
        raise ValueError("A patient was counted twice or does not belong to the round")
    if standings(body["episodes"], body["lost"], n) != body["standings"]:
        raise ValueError("The episodes give another ranking")
    if folder:
        for x in body["episodes"]:
            name = f"{x['case']}-{x['policy']}"
            r = study.read(folder, x["case"], x["policy"], body["profile"])
            if r is None or r["hidden"] != body["cases"][x["case"]]:
                raise ValueError(f"{name} is missing or is another patient")
            if json.loads(json.dumps(report.episode(r))) != x:
                raise ValueError(f"{name} ended otherwise")
    return len(met)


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
                play.play(args.agent, fd=fd, output=output, timeout=args.timeout)
        elif args.step == "compare":
            for _ in play.compare(args.policy, args.workers):
                pass
            print(markdown(play.ranking(), play.n))
        elif args.step == "rank":
            print(markdown(play.ranking(), play.n))
        else:
            print(play.open())
