"""Outside policies for l4-flavectomy. They need Python 3.10 and nothing else.

On version 1 it slides the footplate under the ligament and closes where the side force
comes, or after one millimetre. It never stops the water, so the dura may come without a
force that warns. On version 2 it first feels how high the ligament hangs and goes in
there, which closes the gap that dura comes through. Replace `steps`.

It never looks. Leave out `look` if your policy does: `picture` in `laminotomy.py` turns
`rgb_png` into an array.
"""

import argparse
import math
import shlex
from pathlib import Path

from laminotomy import connect

STEP_MM = 1.0  # further with each bite
FELT_N = 0.15


class InSmallBites:
    """One command every 0.1 s, written as a sequence."""

    def __init__(self, hello):
        self.plan = hello["plan"]
        self.obs = None
        self.sequence = self.steps()

    def __call__(self, obs):
        self.obs = obs
        return next(self.sequence)

    def force(self):
        """Mean force across the spine and up over the last 0.1 s, in N."""
        rows = self.obs["force"]
        return [sum(row[k] for row in rows) / len(rows) for k in (0, 1)]

    def order(self, velocity=(0.0, 0.0, 0.0), close=False):
        water = self.plan["water_cm"]
        order = dict(velocity_mm_s=list(velocity), close=close, water_cm=water)
        return dict(order, look=False)

    def move(self, x, y, z, speed, until=lambda: False):
        """Towards a point until the tip is there, is held back, or is told to stop."""
        still = 0
        while still < 2 and not until():
            way = [a - b for a, b in zip((x, y, z), self.obs["tip_mm"])]
            far = max(map(abs, way))
            if far < 0.005:
                return
            before = self.obs["tip_mm"]
            yield self.order([v / max(0.1, far / speed) for v in way])
            still = still + 1 if math.dist(before, self.obs["tip_mm"]) < 0.005 else 0

    def beside(self, row, edge, up):
        """Over to the edge of this row, raised, and down beside it."""
        fast, high = self.plan["speed_mm_s"], self.plan["raised_mm"]
        x, y, z = self.obs["tip_mm"]
        yield from self.move(min(x, edge - 0.5), y, z, fast)
        yield from self.move(min(x, edge - 0.5), high, z, fast)
        yield from self.move(edge - 0.5, high, row, fast)
        self.zero = self.force()
        while self.obs["jaws"] == "full":
            yield self.order()
        yield from self.move(edge - 0.5, up, row, fast)

    def bite(self):
        """Close the jaws. Returns how far this row is gone."""
        taken = self.obs["tip_mm"][0] - self.plan["rim_mm"]
        yield self.order(close=True)
        while self.obs["jaws"] == "closing":
            yield self.order()
        return taken

    def steps(self):
        p = self.plan
        low, goal = -p["height_error_mm"], p["far_mm"] + p["side_error_mm"]

        def felt():
            return abs(self.force()[0] - self.zero[0]) > FELT_N

        for row in p["rows_mm"]:
            edge = p["edge_mm"]
            while edge < goal - 0.001:
                yield from self.beside(row, edge, low)
                # In under the ligament until something holds the footplate back.
                end = min(edge + STEP_MM, goal) + p["rim_mm"]
                yield from self.move(end, low, row, 2.0, felt)
                edge = max(edge, (yield from self.bite()))
        yield from self.out()

    def out(self):
        x, y, z = self.obs["tip_mm"]
        yield from self.move(-8.0, y, z, self.plan["speed_mm_s"])
        yield dict(report="removed")


class AtItsHeight(InSmallBites):
    """Touches the ligament first, goes in right below it and keeps the rows level."""

    def order(self, *command, **more):
        return dict(super().order(*command, **more), lens="above")

    def steps(self):
        p = self.plan
        rim, goal = p["rim_mm"], p["far_mm"] + p["side_error_mm"]
        edges = dict.fromkeys(p["rows_mm"], p["edge_mm"])

        def push():
            """Nothing should touch the footplate. In any direction this is too much."""
            return math.hypot(*(a - b for a, b in zip(self.force(), self.zero)))

        # Under the edge, and slowly up until the ligament pushes back.
        row = p["rows_mm"][0]
        yield from self.beside(row, edges[row], -p["height_error_mm"])
        x = edges[row] + rim
        yield from self.move(x, -p["height_error_mm"], row, 2.0)
        yield from self.move(x, p["raised_mm"] - 0.1, row, 0.5, lambda: push() > 0.06)
        height = self.obs["tip_mm"][1] - 0.1
        while min(edges.values()) < goal - 0.001:
            row = min(edges, key=edges.get)  # the one that is furthest behind
            edge = edges[row]
            yield from self.beside(row, edge, height)
            end = min(edge + p["bite_mm"], goal) + rim
            yield from self.move(end, height, row, 2.0, lambda: push() > 0.08)
            if self.obs["tip_mm"][0] < min(edge + 0.3, goal) + rim:
                # It was pushed back at once. A little further, and bite again.
                yield from self.move(min(edge + 0.3, goal) + rim, height, row, 2.0)
            edges[row] = max(edge, (yield from self.bite()))
        yield from self.out()


TASKS = {
    "l4-flavectomy/1": ("drillbench.flavectomy-stream/1", InSmallBites),
    "l4-flavectomy/2": ("drillbench.flavectomy-stream/2", AtItsHeight),
}


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", default="example")
    p.add_argument("--task", choices=TASKS, default="l4-flavectomy/1")
    destination = p.add_mutually_exclusive_group(required=True)
    destination.add_argument("--folder", type=Path)
    destination.add_argument(
        "--exam", help="Host command for a ranked round, such as 'ssh exam@host'"
    )
    p.add_argument("--studio", type=Path, default=root / "studio")
    p.add_argument("--practice", action="store_true")
    p.add_argument("--case", nargs="*", default=[])
    args = p.parse_args()
    form, policy = TASKS[args.task]
    if args.exam is not None:
        command = shlex.split(args.exam)
        if args.case or args.practice or not command:
            p.error("--exam expects a host command and plays the entire draw")
        print(connect(command, policy, form))
        return
    command = [args.studio, "flavectomy", "--agent", args.agent, "--task", args.task]
    command += ["--folder", args.folder.resolve()]
    if args.practice:
        command += ["--practice"]
    if args.case:
        command += ["--case", *args.case]
    print(connect(list(map(str, command)), policy, form))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
