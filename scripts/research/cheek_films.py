"""Films of finished laser operations, which the evaluation page plays.

The stored commands are given once more to the same skin. Every picture that the policy
took and the end have to come out as they were, or there is no film.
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
    for name in args.names:
        path = args.folder / f"{name}.film"
        if path.exists():
            continue
        record = json.loads(path.with_suffix(".json").read_text())
        records.verify(record)
        made = film(record, patient(record["hidden"]), device=args.device)
        records.keep(path, made)
        print(f"{path.name}, {len(made) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
