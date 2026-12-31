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

    def __init__(self, hello):
        if hello["task"] != "l4-laminotomy/4-dry":
            raise ValueError("Expected CPU practice")
        super().__init__(dict(hello, task="l4-laminotomy/4", water={}))

    def __call__(self, obs):
        reply = super().__call__(obs)
        if "report" in reply:
            reply["report"].pop("bleeding")
        else:
            reply.pop("water")
        return reply


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="p01.4")
    args = parser.parse_args()
    studio = Path(__file__).resolve().parents[2] / "studio"
    completed = connect([studio, "dry", "--stdio", "--case", args.case], Wrist)
    print(json.dumps(completed["practice_results"][0], indent=2))
