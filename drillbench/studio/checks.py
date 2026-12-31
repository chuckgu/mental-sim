"""The questions of l4-laminotomy-check/1 for people who answer them on a page.

A question comes without its answer. The answer is a request of its own, so the
page cannot show it by accident. Both files are public.
"""

import json
from pathlib import Path
import random
from zipfile import ZipFile

from ..atlas import BASE
from .catalog import Missing
from .evaluation import load

SET = BASE / "benchmarks" / "laminotomy-check.zip"
ROUND = 12  # questions


class Checks:
    def __init__(self, path=SET):
        self.path = Path(path)
        self._head = None

    def _set(self):
        """What a participant gets, by question."""
        if not self.path.is_file():
            raise Missing()
        stamp = self.path.stat().st_mtime_ns
        if self._head is None or self._head[0] != stamp:
            with ZipFile(self.path) as z:
                head = json.loads(z.read("questions.json"))
            self._head = stamp, head, {q["id"]: q for q in head["questions"]}
        return self._head[1:]

    def _key(self):
        return load(self.path.with_suffix(".json"))["answers"]

    def _others(self):
        """What the published watchers answered. The page works without them."""
        path = self.path.with_name(self.path.stem + "-scores.json")
        return load(path) if path.is_file() else {}

    def round(self, seed):
        """Questions of one round. The same number gives everybody the same ones.

        No two are about one state, because the answer to one gives the other away.
        A case comes again only after all the others, for the same reason. Half of
        the actions are wrong, and the kinds of states take turns.
        """
        if type(seed) is not int or not 0 <= seed < 10**6:
            raise ValueError("Expected the number of a round")
        head, asked = self._set()
        key, states = self._key(), {}
        for name, k in key.items():
            states.setdefault((k["case"], k["policy"], k["at_s"]), []).append(name)
        dice, kinds = random.Random(seed), {}
        for names in states.values():
            kind = tuple(sorted(asked[n]["action"] for n in names))
            kinds.setdefault(kind, []).append(names)
        turns = {k: [0, dice.random()] for k in sorted(kinds)}
        cases = dict.fromkeys((k["case"] for k in key.values()), 0)
        chosen = []
        for hold in dice.sample([True, False] * (ROUND // 2), ROUND):
            fit = [
                ((cases[key[name]["case"]], *turns[kind]), kind, i, name)
                for kind, some in kinds.items()
                for i, names in enumerate(some)
                for name in names
                if key[name]["hold"] is hold
            ]
            if not fit:
                continue
            fewest = min(x[0] for x in fit)
            _, kind, i, name = dice.choice([x for x in fit if x[0] == fewest])
            turns[kind][0] += 1
            cases[key[name]["case"]] += 1
            kinds[kind].pop(i)
            chosen.append(name)
        return dict(
            task=head["task"],
            seed=seed,
            total=len(asked),
            columns=head["columns"],
            radius_mm=head["plan"]["radius_mm"],
            questions=[asked[n] for n in chosen],
        )

    def answer(self, name):
        """The right answer to one question, and what the watchers said."""
        key = self._key()
        if name not in key:
            raise Missing()
        said = {
            agent: dict(hold=x["answers"][name]["hold"])
            for agent, x in self._others().items()
            if name in x["answers"]
        }
        return dict(key[name], id=name, others=said)

    def picture(self, name):
        with ZipFile(self.path) as z:
            try:
                return z.read(f"pictures/{name}")
            except KeyError:
                raise Missing() from None
