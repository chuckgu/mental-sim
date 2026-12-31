"""How much resistance is left when the inner cortex opens? Arm and bone only.

The water does not push the arm, so these are the loads of whole episodes. The
practice cases are cut right through in thin layers, by the law of each version
of l4-laminotomy. Two limits of the reference policies follow, each halfway
between the layers that it has to tell apart.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

from drillbench.studio.laminotomy import PLAN, Laminotomy
from drillbench.studio.laminotomy_two import version
from drillbench.studio.live import Machine

from .laminotomy_outside import practice
from .laminotomy_policy import BESIDE, LIMITS, RULES, A, B, Careful


class Bare:
    """The arm and the bone of an episode, without water, blood or pictures."""

    _arm = Laminotomy._arm
    opened_mm2 = Laminotomy.opened_mm2

    def __init__(self, case):
        self._case = case
        self._shift = np.array([0.0, 0.0, case.rise_mm])
        start = np.array(PLAN.start_mm) - self._shift
        self.machine = Machine(version(case)._specimen(case), start_mm=start, rpm=0.0)
        self.entry = SimpleNamespace(bath=SimpleNamespace(elapsed_us=0))

    def observe(self):
        arm = self._arm()
        return SimpleNamespace(
            time_s=self.entry.bath.elapsed_us * 1.0e-6,
            tip_mm=tuple(map(float, arm[-1, :3])),
            arm=arm,
            mouth_mm=BESIDE,
        )

    def aim(self, motion):
        """The same motion in the frame of the specimen."""
        if motion.target_mm is None:
            return motion
        goal = np.asarray(motion.target_mm, float) - self._shift
        return replace(motion, target_mm=tuple(map(float, goal)))

    def step(self, motion):
        bath = self.entry.bath
        bath.elapsed_us += 100_000
        self.machine.run(bath.elapsed_us, self.aim(motion)(self.machine.world))
        return self.observe()


class Through(Careful):
    """Cuts on through the bone and notes the load of every thin layer."""

    def __init__(self, bare):
        super().__init__([r for r in RULES if r != "touch"])
        self.bare = bare
        self.rows = []

    def steps(self):
        yield from self.touch_off()
        yield from self.start()
        yield from self.bulk()
        ends = B, A
        while self.bottom < self.bare._case.thickness_mm + 0.75:
            load = yield from self.layer(*ends, self.bottom + 0.3, 2.0)
            self.rows.append((self.bottom, load, self.bare.opened_mm2))
            ends = ends[::-1]
        yield None


def layers(case):
    """Depth, load over the hardest layer before, and opening after each layer."""
    bare = Bare(case)
    policy = Through(bare)
    o = bare.observe()
    while (command := policy(o)) is not None:
        o = bare.step(command.arm)
    hardest = np.maximum.accumulate([load for _, load, _ in policy.rows])
    return [
        (depth, float(load / most), opened)
        for (depth, load, opened), most in zip(policy.rows[1:], hardest)
    ]


def halfway(found):
    """Limits between bone, a layer that opens it, and one that meets the edges."""
    shut = [x for rows in found for _, x, opened in rows if not opened]
    first, second = zip(
        *([x for _, x, opened in rows if opened][:2] for rows in found)
    )
    return dict(
        open=0.5 * (min(shut) + max(first)), wide=0.5 * (min(first) + max(second))
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = {
            task: {k: pool.submit(layers, case) for k, case in practice(task)}
            for task in LIMITS
        }
        for task, rows in jobs.items():
            found = {k: job.result() for k, job in rows.items()}
            print(task)
            for k, table in found.items():
                text = "  ".join(f"{d:.2f} mm {x:.2f} {a:4.1f}" for d, x, a in table)
                print(f"  {k}  {text}")
            limits = halfway(found.values())
            print("  halfway", {k: round(v, 3) for k, v in limits.items()}, flush=True)


if __name__ == "__main__":
    main()
