"""Compare custom import to the pinned public route without publishing any CT."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import tempfile

import numpy as np

from drillbench.atlas.fetch import local
from drillbench.navigation import ASSETS, CASES, DEVELOPMENT
from drillbench.studio.cases import import_pair
from drillbench.studio.core import Runtime
from drillbench.studio.rig import ENGINE


def evaluate(code):
    def source(name):
        return local(name) if code in DEVELOPMENT else ASSETS / name

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        meta = import_pair(
            ws, source(f"verse{code}.nii.gz"), source(f"verse{code}_seg.nii.gz")
        )
        fixture = meta["case"]
        e = Runtime(ws)
        public = e.lab.get(code).b
        imported = e.lab.get(fixture).b
        result = dict(
            case=code,
            max_transform_delta=float(
                np.max(
                    np.abs(
                        np.array(public.meta["fixture_to_ras"])
                        - imported.meta["fixture_to_ras"]
                    )
                )
            ),
            changed_hu_cells=int(np.count_nonzero(public.hu != imported.hu)),
            changed_stock_cells=int(
                np.count_nonzero(public.initial != imported.initial)
            ),
            changed_targets=int(np.count_nonzero(public.goal != imported.goal)),
            digests_match={},
        )
        for policy in ("rig_goal", "rig_access"):
            for lag in (0, 1):
                digests = [
                    e.open(ct, policy, lag)["paths"][0]["digest"]
                    for ct in (code, fixture)
                ]
                result["digests_match"][f"{policy}-{lag * 100}"] = (
                    digests[0] == digests[1]
                )
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(evaluate, CASES))
    trials = [value for item in records for value in item["digests_match"].values()]
    data = dict(
        engine=ENGINE,
        cases=len(records),
        trials=len(trials),
        identical_trials=sum(trials),
        records=records,
    )
    args.out.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    print(f"{sum(trials)} of {len(trials)} trials identical")
    if not all(trials) or any(
        r[k] != 0
        for r in records
        for k in (
            "max_transform_delta",
            "changed_hu_cells",
            "changed_stock_cells",
            "changed_targets",
        )
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
