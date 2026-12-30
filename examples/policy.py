"""Run locally as .studio-env/bin/python -m examples.policy --out trial.json."""

import argparse
import json
from pathlib import Path

from drillbench.studio.sdk import example_policy, make_entry


class Agent:
    def reset(self):
        self.retracting = False

    def __call__(self, obs):
        # Replace this method with your controller. Inputs are detached samples.
        # Optional RGB is available with --rgb. No score or true depth is supplied.
        if not self.retracting:
            action = example_policy(obs)
            if action != "lift":
                return action
            self.retracting = True
        return "lift"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--track", choices=["quick", "stress", "precision"], default="quick"
    )
    parser.add_argument("--agent", default="my-controller-v1")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = make_entry(args.track, args.agent, Agent(), rgb=args.rgb)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(f"Ready for ./studio score {args.out}")


if __name__ == "__main__":
    main()
