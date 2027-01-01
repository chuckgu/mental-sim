"""External CPU example. Reuse the simple force client without any water fields."""

import argparse
import json
from pathlib import Path

if __package__:
    from .laminotomy import ByForce, connect
else:
    from laminotomy import ByForce, connect


class Wrist(ByForce):
    """A small starter client, distinct from the benchmark's reference policies."""

    def __init__(self, hello, lens=None):
        if hello["task"] != "l4-laminotomy/4-dry":
            raise ValueError("Expected CPU practice")
        super().__init__(dict(hello, task="l4-laminotomy/4", water={}))
        self.lens = lens

    def __call__(self, obs):
        if "ct" in obs:
            # The first packet of each CT episode supplies its own estimate.
            self.plan = dict(self.plan, thickness_mm=obs["ct"]["thickness_mm"])
        reply = super().__call__(obs)
        if "ct" in obs and self.lens is not None:
            reply["lens"] = self.lens
        if "report" in reply:
            reply["report"].pop("bleeding")
        else:
            reply.pop("water")
        return reply


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="p01.4")
    parser.add_argument("--lamina", metavar="SITE")
    parser.add_argument("--lens", choices=("head", "tail"))
    args = parser.parse_args()
    if args.lens and not args.lamina:
        parser.error("--lens requires --lamina")
    studio = Path(__file__).resolve().parents[2] / "studio"
    cmd = [studio, "dry", "--stdio", "--case", args.case]
    if args.lamina:
        cmd += ["--lamina", args.lamina]
    completed = connect(cmd, lambda hello: Wrist(hello, args.lens))
    print(json.dumps(completed["practice_results"][0], indent=2))
