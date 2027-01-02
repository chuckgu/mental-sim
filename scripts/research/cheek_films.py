"""Films of finished laser operations, which the evaluation page plays.

The stored commands are given once more to the same skin. Every picture that the policy
took and the end have to come out as they were, or there is no film. Films of one
patient that are made together are cut through the same injuries, for a comparison.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

from drillbench.exam import records
from drillbench.face.cheek_film import film

from .cheek_study import patient


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="with the records, for the films as well")
    p.add_argument("names", nargs="+", help="such as q01.v-tested")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    stored = {
        n: json.loads((args.folder / f"{n}.json").read_text()) for n in args.names
    }
    hurt = {}
    for record in stored.values():
        records.verify(record)
        hurt.setdefault(record["case"], []).extend(record["summary"]["hurt_mm"])
    for name, record in stored.items():
        path = args.folder / f"{name}.film"
        if path.exists():
            continue
        more = dict(hurt=hurt[record["case"]], device=args.device)
        made = film(record, patient(record["hidden"]), **more)
        records.keep(path, made)
        print(f"{path.name}, {len(made) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
