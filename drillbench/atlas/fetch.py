"""Fetch only pinned public training pairs. Keep source volumes outside the server."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import ASSETS, BASE

BASEURL = "https://huggingface.co/datasets/MedOtter/VERSE20/resolve/b1452353ccd4f4a0b665a68df8e6a1e61c6e3110/"
MANIFEST = json.loads((ASSETS / "verSe.json").read_text())


def local(name):
    if name == "verse005_seg.nii.gz":
        return BASE / "assets/v3/spine" / name
    if name == "verse005.nii.gz":
        return BASE / "assets/v4" / name
    return ASSETS / name


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(key, *, manifest=MANIFEST, dest=None):
    p = local(Path(key).name) if dest is None else dest / Path(key).name
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        tmp = p.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "--fail",
                "-sSL",
                "--retry",
                "3",
                "--max-time",
                "180",
                BASEURL + key,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        if checksum(tmp) != manifest[key]:
            raise ValueError(key)
        tmp.replace(p)
    if checksum(p) != manifest[key]:
        raise ValueError(key)
    print("verified", p.name, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, MANIFEST))
