"""Sealed, single-attempt comparisons, independent of the simulator.

A task supplies the patient draw and interprets the records. A round binds
that choice before the draw. Only the task's protocol accepts policy actions.
"""

from collections import Counter
from collections.abc import Callable, Container, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
import secrets

from . import records


@dataclass(frozen=True)
class Task:
    """A task registration, indexed by its public task identifier."""

    format: str
    maximum: int
    plan: dict
    kind: str
    profile: Callable[[], dict]
    patients: Callable[[int, str], Iterable[tuple[str, object]]]
    episode: Callable[[dict], dict]
    summarise: Callable[[list[dict], dict], dict]
    # A released task can have its own byte representation and checksum.
    read: Callable[[Path, str, str, dict], dict | None] = records.read
    # The fingerprint of all that plays and judges a round, robots included. With it the
    # seal covers the profile and this. Rounds that were sealed earlier have none.
    referee: Callable[[], str] | None = None
    robots: Container[str] = ()  # of the program. Each has to meet every patient.


def seal(notice, key):
    """The published commitment to the key and to what is done with it."""
    said = [notice[k] for k in ("format", "task", "patients", "word_from")]
    if "referee" in notice:
        said += [records.digest(notice["profile"]), notice["referee"]]
    return sha256("\n".join(map(str, (*said, key))).encode()).hexdigest()


class Round:
    """A notice, its key and the episodes collected for the same group of patients.

    Subclasses register their task IDs and connect the task's stream or runner.
    Consume the patient on the first accepted answer, including a direct report.
    """

    tasks: Mapping[str, Task]
    default_task: str
    default_count: int

    @classmethod
    def task_for(cls, name):
        if name not in cls.tasks:
            raise ValueError(f"Unknown task {name}")
        return cls.tasks[name]

    @classmethod
    def new(cls, folder, task=None, n=None, word_from=""):
        """Publish the notice before the optional public word becomes known."""
        if task is None:
            task = cls.default_task
        if n is None:
            n = cls.default_count
        rules = cls.task_for(task)
        if not 2 <= n <= rules.maximum:
            raise ValueError(f"A round has 2 to {rules.maximum} patients")
        folder = Path(folder)
        folder.mkdir(parents=True)
        key = secrets.token_hex(32)
        path = folder / "key.txt"
        path.touch(mode=0o600)
        path.write_text(key + "\n")
        notice = dict(
            format=rules.format, task=task, patients=n, word_from=word_from, word=""
        )
        judges = dict(referee=rules.referee()) if rules.referee else {}
        bound = notice | dict(profile=rules.profile()) | judges
        notice.update(
            seal=seal(bound, key),
            drawn=date.today().isoformat(),
            profile=bound["profile"],
            **judges,
        )
        (folder / "notice.json").write_text(json.dumps(notice, indent=1) + "\n")
        return notice

    @classmethod
    def drawn(cls, notice, key):
        if notice["word_from"] and not notice["word"]:
            raise ValueError(
                f"The round waits for its public word: {notice['word_from']}"
            )
        if notice["profile"]["task"] != notice["task"]:
            raise ValueError("The profile belongs to a different task")
        draw = cls.task_for(notice["task"]).patients
        cases = dict(draw(notice["patients"], key + notice["word"]))
        if len(cases) != notice["patients"]:
            raise ValueError("The draw did not give the announced number of patients")
        return cases

    def __init__(self, folder):
        self.folder = Path(folder)
        self.notice = json.loads((self.folder / "notice.json").read_text())
        self.task, self.n = self.notice["task"], self.notice["patients"]
        self.rules = self.task_for(self.task)
        self.key = (self.folder / "key.txt").read_text().strip()
        if (
            self.notice["format"] != self.rules.format
            or seal(self.notice, self.key) != self.notice["seal"]
        ):
            raise ValueError("The key is not the one that was sealed")

    @cached_property
    def cases(self):
        return self.drawn(self.notice, self.key)

    def mix(self, word):
        """Add the named public word once, without drawing another key."""
        if not word or not self.notice["word_from"] or self.notice["word"]:
            raise ValueError("This round does not wait for a word")
        self.notice["word"] = word
        text = json.dumps(self.notice, indent=1) + "\n"
        (self.folder / "notice.json").write_text(text)

    def ready(self):
        if self.rules.profile() != self.notice["profile"]:
            raise ValueError("The simulator has changed since the round was drawn")
        if "referee" in self.notice and self.rules.referee() != self.notice["referee"]:
            raise ValueError("The referee has changed since the round was drawn")
        return self.notice["profile"]

    def mark(self, label, agent):
        return self.folder / f"{label}-{agent}.begun"

    def remaining(self, agent):
        self.ready()
        left = [x for x in self.cases if not self.mark(x, agent).exists()]
        if not left:
            raise ValueError(
                f"{agent} has met every patient of this round. "
                "Each entry has one attempt. "
                "The host can review it with ./studio exam rank FOLDER."
            )
        return left

    def consume(self, label, agent):
        """A disconnect after this point leaves a spent attempt, even without a record."""
        if label not in self.cases:
            raise ValueError("Unknown patient")
        self.mark(label, agent).touch(exist_ok=False)

    def agents(self):
        """Include policies with no completed episodes."""
        found = set()
        for label in self.cases:
            for path in self.folder.glob(f"{label}-*"):
                if path.suffix in (".begun", ".json"):
                    found.add(path.stem[len(label) + 1 :])
        return sorted(found)

    def lines(self):
        lines, lost = [], {}
        for agent in self.agents():
            for label, case in self.cases.items():
                r = self.rules.read(self.folder, label, agent, self.notice["profile"])
                if r is None:
                    if self.mark(label, agent).exists():
                        lost.setdefault(agent, []).append(label)
                elif json.loads(json.dumps(records.parameters(case))) != r["hidden"]:
                    raise ValueError(f"{label}-{agent} is another patient")
                else:
                    lines.append(self.rules.episode(r))
        return lines, lost

    def ranking(self):
        """Publish aggregate scores only while a round is sealed."""
        lines, lost = self.lines()
        return standings(lines, lost, self.n)

    def open(self):
        """Publish the patients, records and key after the last participant."""
        lines, lost = self.lines()
        cases = {label: records.parameters(case) for label, case in self.cases.items()}
        table = self.rules.summarise(lines, cases)
        rows = standings(lines, lost, self.n)
        body = dict(
            self.notice,
            key=self.key,
            plan=self.rules.plan,
            cases=cases,
            policies={k: table[k] for k in (r["agent"] for r in rows) if k in table},
            episodes=lines,
            lost=lost,
            standings=rows,
        )
        path = self.folder / f"round.{self.rules.kind}.json"
        path.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
        return path

    @classmethod
    def check(cls, body, folder=None):
        """Verify the published round on a CPU. With a folder also rejudge each record."""
        n, key = body["patients"], body["key"]
        rules = cls.task_for(body["task"])
        if body["format"] != rules.format or seal(body, key) != body["seal"]:
            raise ValueError("The key does not fit the seal")
        cases = {
            label: records.parameters(case)
            for label, case in cls.drawn(body, key).items()
        }
        if json.loads(json.dumps(cases)) != body["cases"]:
            raise ValueError("The key draws other patients")
        met = [(x["case"], x["policy"]) for x in body["episodes"]]
        met += [
            (label, agent) for agent, left in body["lost"].items() for label in left
        ]
        if len(set(met)) != len(met) or {label for label, _ in met} - set(cases):
            raise ValueError(
                "A patient was counted twice or does not belong to the round"
            )
        if standings(body["episodes"], body["lost"], n) != body["standings"]:
            raise ValueError("The episodes give another ranking")
        for row in body["standings"]:
            if row["agent"] in rules.robots and (row["lost"] or row["met"] < n):
                raise ValueError(
                    f"{row['agent']} is a robot of the program. "
                    f"It has to finish all {n} patients"
                )
        if folder:
            for x in body["episodes"]:
                name = f"{x['case']}-{x['policy']}"
                r = rules.read(folder, x["case"], x["policy"], body["profile"])
                if r is None or r["hidden"] != body["cases"][x["case"]]:
                    raise ValueError(
                        f"{name} is missing or is another patient. "
                        f"Restore {name}.json from the same round and run check again."
                    )
                if json.loads(json.dumps(rules.episode(r))) != x:
                    raise ValueError(f"{name} ended otherwise")
        return len(met)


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
        clock = records.spread([x["time_s"] for x in mine.values()])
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
    for r in rows:
        if r["lost"]:
            out += ["", f"`{r['agent']}`: 시작한 {r['lost']}명은 기록이 없습니다."]
    return "\n".join(out)
