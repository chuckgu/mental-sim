"""The versions of the ligament task, for outside policies and for ranked rounds."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from types import ModuleType

import numpy as np

from drillbench.exam import rounds
from drillbench.studio import flavectomy_stream, flavectomy_two_stream

from . import (
    flavectomy_report,
    flavectomy_study,
    flavectomy_two_report,
    flavectomy_two_study,
)

FORMAT = "drillbench.flavectomy-exam/1"
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,39}")
PUBLISHED = Path(__file__).resolve().parents[2] / "benchmarks"
REFERENCES = ("plan", "careful", "pressed")


@dataclass(frozen=True)
class Edition:
    """A version supplies the same draw ranges, record reader and judge as its study."""

    study: ModuleType
    report: ModuleType
    stream: ModuleType
    references: tuple

    def check_name(self, agent):
        if not NAME.fullmatch(agent):
            raise ValueError(
                "--agent needs 1 to 40 lowercase letters, digits, . _ or -. "
                "Start with a letter or digit, e.g. lab-v1."
            )
        if agent in self.study.policy.policies():
            raise ValueError(
                f"{agent} is a reference policy. Choose another --agent, e.g. lab-v1."
            )

    def patients(self, n, key):
        """Stratify each coordinate independently, including the logarithmic ones."""
        s = self.study
        material = json.dumps([FORMAT, s.TASK, n, key], separators=(",", ":")).encode()
        rng = np.random.default_rng(int.from_bytes(sha256(material).digest(), "big"))
        if hasattr(s, "draw"):
            yield from s.draw("x", n, rng)
            return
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

    @property
    def kind(self):
        """Ends the name of its tables: `flavectomy`, then `flavectomy-2`."""
        name, version = self.study.TASK.removeprefix("l4-").split("/")
        return name if version == "1" else f"{name}-{version}"

    def split(self, name):
        """Practice or evaluation patients. Those of a round are in its table."""
        if name in self.study.SPLITS:
            return dict(self.study.patients(name))
        path, out = PUBLISHED / f"{self.kind}.json", {}
        body = json.loads(path.read_text()) if path.is_file() else {}
        if "cases" not in body:
            raise ValueError("Nobody knows these patients before their round is over")
        for label, c in body["cases"].items():
            band = c["band"] and self.study.Band(**c["band"])
            c = c | dict(band=band, zero_n=tuple(c["zero_n"]))
            out[label] = self.study.Case(**c)
        return out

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
            raise ValueError(
                f"{label}-{name} has a missing or changed film. "
                f"Restore {path.name} from the same round before checking again."
            )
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
            maximum=48,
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
    ),
    flavectomy_two_study.TASK: Edition(
        flavectomy_two_study,
        flavectomy_two_report,
        flavectomy_two_stream,
        ("touch", "by_eye", "no_level", "no_feel"),
    ),
}
