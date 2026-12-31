"""Locate the first broken instruction using the Studio replay's own clock.

Called offline after practice or evaluation, never from a running policy.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from urllib.parse import urlencode

from drillbench.studio.evaluation import Evaluation
from examples.learning import records


def link(split, episode):
    at = {
        name: row["broken_s"]
        for name, row in episode["directives"].items()
        if row["broken_s"] is not None
    }
    when = min(at.values(), default=None)
    first = sorted(name for name, t in at.items() if t == when)
    args = dict(set=split, case=episode["case"], a=episode["policy"])
    if when is not None:
        args["t"] = f"{when:.1f}"
    return dict(
        case=episode["case"],
        first=first,
        time_s=when,
        path="/evaluation?" + urlencode(args),
    )


def review(folder, splits):
    viewer = Evaluation(folder)
    index = {}
    for split in splits:
        groups = index[split] = {}
        for path in sorted(folder.glob(f"act-*.{split}.json")):
            report = json.loads(path.read_text())
            policy = path.name.removesuffix(f".{split}.json")
            links = []
            for item in report["episodes"]:
                if item["policy"] != policy:
                    raise ValueError("Policy differs from the replay table")
                replay = viewer.episode(item["case"], policy)
                broken = {rule for rule, r in item["directives"].items() if r["broken"]}
                if broken != {
                    rule
                    for rule, r in replay["directives"].items()
                    if r["broken_s"] is not None
                }:
                    raise ValueError("Instruction times disagree with the trial")
                links.append(link(split, replay))
            counts = Counter("+".join(x["first"]) or "none" for x in links)
            groups[policy] = dict(first=dict(counts), replays=links)
            print(split, policy, "first broken", dict(counts))
            first = next((x for x in links if x["first"]), None)
            if first:
                print(first["path"])
    return index


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--practice", action="store_true")
    args = parser.parse_args()
    splits = ["practice-2"] if args.practice else ["practice-2", "evaluation-2"]
    index = review(args.folder, splits)
    target = args.folder / (
        "practice-replays.json" if args.practice else "replays.json"
    )
    with records.atomic(target) as tmp:
        tmp.write_text(json.dumps(index, indent=2) + "\n")
    print(f"Replay links: {target}")


if __name__ == "__main__":
    main()
