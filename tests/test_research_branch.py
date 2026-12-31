"""Going back leaves no trace of what was tried in between."""

from collections import deque
from dataclasses import replace
from functools import partial
import unittest
import weakref

import numpy as np

from drillbench.engine import wp
from drillbench.studio import laminotomy_two as two
from drillbench.studio.branch import Moment
from drillbench.studio.laminotomy import PLAN, Command, Report
from drillbench.studio.live import Motion
from drillbench.studio.occult import Control


@wp.struct
class Pair:
    field: wp.array(dtype=wp.float32)
    scale: float


@wp.kernel
def _double(pair: Pair):
    i = wp.tid()
    pair.field[i] = pair.scale * pair.field[i]


class Slotted:
    __slots__ = ("open", "__hidden", "never")

    def __init__(self):
        self.open, self.__hidden = [1, 2], 3

    def read(self):
        return list(self.open), self.__hidden, hasattr(self, "never")

    def change(self):
        self.open.append(9)
        self.__hidden = 4


class Holder:
    """One of everything that a task keeps its state in."""

    def __init__(self):
        self.warm = wp.array(np.arange(4.0), dtype=wp.float32)
        self.cold = wp.zeros(4, dtype=wp.float32)
        self.pair = Pair()
        self.pair.field, self.pair.scale = self.warm, 2.0
        self.grid = np.arange(6.0).reshape(2, 3)
        self.column = self.grid[:, 1]
        self.rows = [dict(t=0.0, at=[1.0, 2.0])]
        self.last, self.seen, self.slots = deque([1, 2], maxlen=2), {1}, Slotted()
        self.dice = np.random.default_rng(3)
        self.me = weakref.ref(self)
        count = 0

        def step():
            nonlocal count
            count += 1
            return count

        self.step = step
        self.later = partial(self.act, 2)

    def act(self, turns):
        for _ in range(turns):
            wp.launch(_double, dim=4, inputs=[self.pair])
        self.warm, self.cold = self.cold, self.warm
        self.pair.field, self.pair.scale = self.warm, self.pair.scale + 1.0
        self.column += 1.0
        self.grid = self.grid + 1.0
        self.rows[0]["at"].append(3.0)
        self.rows.append(dict(t=0.1, at=[]))
        self.last.append(self.step())
        self.seen.add(2)
        self.slots.change()
        self.fresh = self.dice.random()

    def state(self):
        d = vars(self)
        return repr(
            (
                [self.warm.numpy(), self.cold.numpy(), self.pair.field.numpy()],
                self.pair.scale,
                [self.grid, self.column, self.rows, self.last, self.seen],
                self.slots.read(),
                self.dice.bit_generator.state,
                sorted(d),
                d.get("fresh"),
            )
        )


class Kinds(unittest.TestCase):
    def test_every_kind_of_state_comes_back(self):
        h = Holder()
        h.later()
        start = h.state()
        moment = Moment(h)
        self.assertGreaterEqual(moment.bytes, h.grid.nbytes + h.warm.capacity)
        h.later()
        first = h.state()
        self.assertNotEqual(first, start)
        h.later()
        for _ in range(2):  # as often as wanted
            moment.back()
            self.assertEqual(h.state(), start)
            h.later()
            self.assertEqual(h.state(), first)

    def test_a_running_iterator_is_refused(self):
        for thing in (iter([1]), (x for x in "ab"), map(str, [1])):
            with self.assertRaisesRegex(TypeError, "cannot be copied"):
                Moment(dict(inner=[thing]))


class Laminotomy(unittest.TestCase):
    def test_a_burr_that_went_astray_leaves_no_trace(self):
        x, y, _ = PLAN.start_mm
        down = [
            Command(Motion((x, y, 1.65 - 0.15 * k), 2.5, PLAN.rpm)) for k in range(9)
        ]
        env = two.Laminotomy(two.Case(rise_mm=0.9, seed=4))
        for command in down[:5]:
            env.step(command)
        here = Moment(env)
        wild = [
            replace(c, arm=Motion((x, y, 0.4), 5.0, PLAN.rpm), water=Control())
            for c in down[5:]
        ]

        def go(commands):
            seen = []
            for command in commands:
                seen.append((env.step(command).image.tobytes(), env.fingerprint()))
            return seen, list(env.trace), env.result(Report("handoff"))

        first = go(down[5:])
        here.back()
        other = go(wild)
        here.back()
        again = go(down[5:])
        for facts in (first[2], other[2], again[2]):
            facts.pop("wall_s")
        self.assertEqual(again, first)
        self.assertGreater(other[2]["removed_mm3"], first[2]["removed_mm3"] + 0.2)
        self.assertGreater(first[2]["removed_mm3"], 0.1)


if __name__ == "__main__":
    unittest.main()
