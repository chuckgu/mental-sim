"""Diagnose reproducibility of Newton's exported soft-contact buffer."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .newton_vbd import Elastic, Protocol, block, solve


class ContactOrder:
    def __init__(self):
        self.fields = {
            k: sha256() for k in ("q", "velocity", "indices", "by_node", "sum")
        }
        self.unordered = 0
        self.steps = 0

    def update(self, q, v, ids, f):
        # A single sphere has at most one active contact record per vertex.
        if (
            ids.ndim != 1
            or f.shape != (len(ids), 3)
            or q.shape != v.shape
            or len(np.unique(ids)) != len(ids)
            or (ids < 0).any()
            or (ids >= len(q)).any()
        ):
            raise ValueError("Expected unique in-range particle IDs")
        order = np.argsort(ids)
        self.unordered += int(np.any(ids != ids[order]))
        self.steps += 1
        size = np.array([len(ids)], np.int32)
        self.fields["q"].update(q)
        self.fields["velocity"].update(v)
        self.fields["indices"].update(size)
        self.fields["indices"].update(ids)
        self.fields["by_node"].update(size)
        self.fields["by_node"].update(ids[order])
        self.fields["by_node"].update(f[order])
        self.fields["sum"].update(f[order].astype(float).sum(axis=0))

    def report(self):
        return dict(
            steps=self.steps,
            unordered=self.unordered,
            **{k: h.hexdigest() for k, h in self.fields.items()},
        )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    order = ContactOrder()
    r = solve(block(), Protocol(), Elastic(), "cuda:0", order=order)
    row = dict(raw=r["digest"], **order.report())
    args.out.write_text(json.dumps(row, indent=2) + "\n")
    print({k: str(v)[:16] for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
