"""An outside policy for l4-flavectomy. Needs Python 3.10 and nothing else.

It slides the footplate under the ligament and closes where the side force comes, or
after one millimetre. It never stops the water, so the dura may come without a force
that warns. Replace `steps`.

It never looks. Leave out `look` if your policy does: `picture` in `laminotomy.py` turns
`rgb_png` into an array.
"""

import argparse
import math
import shlex
from pathlib import Path

from laminotomy import connect

FORMAT = "drillbench.flavectomy-stream/1"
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

    def across(self):
        """Mean force across the spine over the last 0.1 s, in N."""
        rows = self.obs["force"]
        return sum(row[0] for row in rows) / len(rows)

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

    def steps(self):
        p = self.plan
        fast, low = p["speed_mm_s"], -p["height_error_mm"]
        goal = p["far_mm"] + p["side_error_mm"]
        for row in p["rows_mm"]:
            edge = p["edge_mm"]
            while edge < goal - 0.001:
                # Over to the edge, raised, and down beside it.
                x, y, z = self.obs["tip_mm"]
                yield from self.move(min(x, edge - 0.5), y, z, fast)
                yield from self.move(min(x, edge - 0.5), p["raised_mm"], z, fast)
                yield from self.move(edge - 0.5, p["raised_mm"], row, fast)
                zero = self.across()
                while self.obs["jaws"] == "full":
                    yield self.order()
                yield from self.move(edge - 0.5, low, row, fast)
                # In under the ligament until something holds the footplate back.
                end = min(edge + STEP_MM, goal) + p["rim_mm"]

                def felt():
                    return abs(self.across() - zero) > FELT_N

                yield from self.move(end, low, row, 2.0, felt)
                taken = self.obs["tip_mm"][0] - p["rim_mm"]
                yield self.order(close=True)
                while self.obs["jaws"] == "closing":
                    yield self.order()
                edge = max(edge, taken)
        x, y, z = self.obs["tip_mm"]
        yield from self.move(-8.0, y, z, fast)
        yield dict(report="removed")


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", default="example-small-bites")
    destination = p.add_mutually_exclusive_group(required=True)
    destination.add_argument("--folder", type=Path)
    destination.add_argument(
        "--exam", help="Host command for a ranked round, such as 'ssh exam@host'"
    )
    p.add_argument("--studio", type=Path, default=root / "studio")
    p.add_argument("--practice", action="store_true")
    p.add_argument("--case", nargs="*", default=[])
    args = p.parse_args()
    if args.exam is not None:
        command = shlex.split(args.exam)
        if args.case or args.practice or not command:
            p.error("--exam expects a host command and plays the entire draw")
        print(connect(command, InSmallBites, FORMAT))
        return
    command = [args.studio, "flavectomy", "--agent", args.agent]
    command += ["--folder", args.folder.resolve()]
    if args.practice:
        command += ["--practice"]
    if args.case:
        command += ["--case", *args.case]
    print(connect(list(map(str, command)), InSmallBites, FORMAT))


if __name__ == "__main__":
    main()
