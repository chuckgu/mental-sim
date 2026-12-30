"""Provision only checksummed public VerSe pairs, never user recordings."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from ..atlas import ASSETS, BASE
from ..atlas.fetch import MANIFEST, get, local
from ..atlas.geometry import outside
from ..atlas.scans import build, Bone
from ..navigation import ASSETS as EXTRA, CASES, DEVELOPMENT

PINS = BASE / "assets/studio/fixtures.json"
ORIGINS = PINS.with_name("origins.json")


def origin(code):
    if code not in CASES:
        raise ValueError("Unknown public fixture")
    return json.loads(ORIGINS.read_bytes())[code]


def offline():
    return (
        os.environ.get("DRILLBENCH_OFFLINE") == "1"
        or (BASE / ".studio-kit.json").exists()
    )


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pair(code):
    return [code + ".npz", code + "_outer.npz"]


def ready_cases(codes=CASES):
    """Only expose complete, pinned public pairs. Never fetch data in the server."""
    pins = json.loads(PINS.read_text())
    result = []
    for code in codes:
        root = ASSETS if code in DEVELOPMENT else EXTRA
        if all(
            (root / f).is_file() and digest(root / f) == pins[f] for f in pair(code)
        ):
            result.append(code)
    return tuple(result)


def install(code, dest=None):
    if code not in CASES:
        raise ValueError("Unknown public fixture")
    dev = code in DEVELOPMENT
    root = ASSETS if dev else EXTRA
    pins = json.loads(PINS.read_text())
    target = Path(dest) if dest is not None else root
    files = pair(code)
    if all((target / f).is_file() and digest(target / f) == pins[f] for f in files):
        print("Ready", code, flush=True)
        return
    if offline():
        raise ValueError(
            f"Missing or changed offline fixture {code}. Restore from the verified kit."
        )
    manifest = MANIFEST if dev else json.loads((EXTRA / "verSe.json").read_text())
    resolve = local if dev else lambda name: EXTRA / name
    for key in manifest:
        if f"/verse{code}/" in key:
            get(key, manifest=manifest, dest=None if dev else EXTRA)
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        folder = Path(tmp)
        build(
            code,
            assets=folder,
            manifest=manifest,
            resolve=resolve,
            reference_center=origin(code),
        )
        b = Bone(code, assets=folder, cases=(code,))
        v, f, n, k = outside(b)
        np.savez(folder / files[1], v=v, f=f, n=n, k=k)
        for name in files:
            if digest(folder / name) != pins[name]:
                raise ValueError("Fixture differs from pinned build: " + name)
        for name in files:
            (folder / name).replace(target / name)
    print("Prepared", code, flush=True)


def ensure(codes=CASES):
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(install, codes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, action="append")
    args = parser.parse_args()
    ensure(args.case or CASES)


if __name__ == "__main__":
    main()
