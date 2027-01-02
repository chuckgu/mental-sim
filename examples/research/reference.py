"""Record one built-in controller on a practice patient beside your own replay.

From the checkout, run .studio-env/bin/python -m examples.research.reference
with --policy touch --case q09.f2 --folder .build/ligament, for example.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("touch", "follow"), required=True)
    parser.add_argument(
        "--case", required=True, help="q09.f2 for touch, p02.4 for follow"
    )
    parser.add_argument("--folder", type=Path, required=True, help="Your practice folder")
    args = parser.parse_args()

    # Use the same studies and result tables as Studio. No ranked or evaluation
    # patients are selected here.
    if args.policy == "touch":
        from scripts.research.flavectomy_outside import EDITIONS, table

        kit = EDITIONS["l4-flavectomy/2"]
        cases = kit.split("practice")
        study, kind = kit.study, kit.kind + "-practice"
        profile_args = ()
        options = {}
    else:
        from scripts.research.laminotomy_outside import practice, study, table

        task = "l4-laminotomy/4"
        cases = dict(practice(task))
        kind = "practice-4"
        profile_args = (task,)
        options = {"filmed": True}

    if args.case not in cases:
        parser.error(f"For {args.policy}, choose from {', '.join(cases)}")
    version = study.profile(*profile_args)
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    try:
        lines = study.run(
            folder, args.case, cases[args.case], version, [args.policy], **options
        )
        result = table(folder, args.policy, cases, version)
        path = folder / f"{args.policy}.{kind}.json"
        path.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for line in lines:
        print(line)
    if not lines:
        print(f"Reused the existing {args.case} recording for {args.policy}.")
    print(f"Table: {path}")
    print(f"Serve this folder with --evaluation and open /evaluation?set={kind}")


if __name__ == "__main__":
    main()
