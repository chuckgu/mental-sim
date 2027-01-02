"""An outside policy for l4-laminotomy. Needs Python 3.10 and nothing else.

It feels the bone, cuts in layers and stops when the resistance is gone. It never
looks at the picture, so it cannot tell ligament from dura. Replace `steps`.
"""

import argparse
import base64
import json
import math
from pathlib import Path
import shlex
import subprocess

FORMAT = "drillbench.laminotomy-stream/1"
# How much of the resistance is left once the burr is through. The versions cut
# the bone by different laws, and a real drill needs a value of its own.
THROUGH = {
    "l4-laminotomy/1": 0.45,
    "l4-laminotomy/2": 0.57,
    "l4-laminotomy/3": 0.57,
    "l4-laminotomy/4": 0.57,
}


def connect(command, start, form=FORMAT):
    """Launch the simulator and answer it. `start(hello)` returns a new policy.

    A policy is called with one observation and returns a command or a report.
    """
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as simulator:
        first = simulator.stdout.readline()
        if not first:
            raise RuntimeError("The simulator did not start. See stderr.")
        hello = json.loads(first)
        if hello["format"] != form:
            raise ValueError("Unsupported stream")
        episode = None
        for line in simulator.stdout:
            message = json.loads(line)
            if message["type"] == "complete":
                return message
            if message["type"] == "terminal":
                continue
            if message["episode"] != episode:
                episode, policy = message["episode"], start(hello)
            answer = dict(policy(message["obs"]), id=message["id"])
            simulator.stdin.write(json.dumps(answer).encode() + b"\n")
            simulator.stdin.flush()
    raise RuntimeError("The simulator stopped before the end. See stderr.")


def picture(obs):
    """The endoscope picture as an RGB array. Needs NumPy and OpenCV."""
    import cv2
    import numpy as np

    data = np.frombuffer(base64.b64decode(obs["rgb_png"]), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1]


def pixel(point, camera):
    """Where the endoscope shows a point, in mm from the centre of the bone surface."""
    q = [p - o for p, o in zip(point, camera["origin_mm"])]
    x, y, z = (sum(a * b for a, b in zip(axis, q)) for axis in camera["axes"])
    u, v = (camera["focal_px"] * c / max(1.0, z) for c in (x, y))
    r2, m = (u * u + v * v) / (camera["size_px"] / 2) ** 2, 1.0
    for _ in range(5):
        m = 1.0 / (1.0 + camera["k"] * r2 * m * m)
    middle = (camera["size_px"] - 1) / 2
    return u * m + middle, v * m + middle


class ByForce:
    """One command every 0.1 s, written as a sequence."""

    def __init__(self, hello):
        self.plan = hello["plan"]
        self.through = THROUGH[hello["task"]]
        # Suction beside the groove, inflow and reservoir as at the start.
        water = dict(mouth_mm=[1.75, -2.43, 0.8], valve=True, vacuum_mmhg=-80.0)
        self.water = {**hello["water"], **water}
        self.obs = None
        self.sequence = self.steps()

    def __call__(self, obs):
        self.obs = obs
        return next(self.sequence)

    def load(self):
        """Mean size of the wrist force over the last 0.1 s, in N."""
        rows = [math.hypot(*row[3:6]) for row in self.obs["arm"]]
        return sum(rows) / len(rows)

    def move(self, x, y, z, speed, rpm):
        """Towards a point until the burr is there or can go no further."""
        goal, still = [x, y, z], 0
        while math.dist(goal, self.obs["tip_mm"]) > 0.06 and still < 20:
            before = self.obs["tip_mm"]
            arm = dict(target_mm=goal, speed_mm_s=speed, rpm=rpm)
            yield dict(arm=arm, water=self.water)
            still = still + 1 if math.dist(before, self.obs["tip_mm"]) < 0.005 else 0

    def steps(self):
        p, radius = self.plan, self.plan["radius_mm"]
        a, b = p["line_mm"]
        # Touch the bone with the burr at rest.
        z = radius + 1.2
        yield from self.move(*a, z, 5.0, 0.0)
        while self.load() < 0.3:
            z -= 0.05
            yield from self.move(*a, z, 5.0, 0.0)
        surface = self.obs["tip_mm"][2] - radius
        yield from self.move(*a, surface + radius + 0.4, 5.0, 0.0)
        # Back and forth, deeper each time, until the bone no longer resists.
        depth, hardest, floor = 0.0, 0.0, p["thickness_mm"] - 0.75
        while depth < p["thickness_mm"] + 0.6:
            depth += 0.75 if depth < floor else 0.3
            level = surface + radius - depth
            yield from self.move(*a, level, 1.0, p["rpm"])
            loads = []
            for command in self.move(*b, level, 2.0, p["rpm"]):
                yield command
                loads.append(self.load())
            mean = sum(loads) / max(1, len(loads))
            if depth > floor and mean < self.through * hardest:
                break
            hardest = max(hardest, mean) if depth > floor else 0.0
            a, b = b, a
        x, y, z = self.obs["tip_mm"]
        yield from self.move(x, y, z + 1.5, 6.0, p["rpm"])
        yield from self.move(x, y, 9.0, 6.0, 0.0)
        yield dict(report=dict(outcome="opened", tissue="ligament", bleeding="dry"))


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", default="example-force")
    p.add_argument("--folder", type=Path)
    p.add_argument("--studio", type=Path, default=root / "studio")
    p.add_argument("--task", default="l4-laminotomy/1")
    p.add_argument("--practice", action="store_true")
    p.add_argument("--case", nargs="*", default=[])
    p.add_argument("--exam", help="How to reach a ranked round: 'ssh exam@host'")
    args = p.parse_args()
    if args.exam:
        print(connect(shlex.split(args.exam), ByForce))
        return
    if not args.folder:
        p.error("--folder is needed for the results")
    command = [args.studio, "laminotomy", "--agent", args.agent]
    command += ["--folder", args.folder.resolve(), "--task", args.task]
    if args.practice:
        command += ["--practice"]
    if args.case:
        command += ["--case", *args.case]
    print(connect(list(map(str, command)), ByForce))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
