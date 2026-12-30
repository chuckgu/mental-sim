"""Verify extracted release files with Python's standard library before setup."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import re
import sys

MANIFEST = "MANIFEST.sha256"
KIT = ".studio-kit.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def valid(name):
    path = PurePosixPath(name)
    return (
        bool(path.parts)
        and not path.is_absolute()
        and str(path) == name
        and ".." not in path.parts
        and not any(c in name for c in "\r\n\t\\\0")
    )


def verify_files(root):
    root = root.resolve()
    receipt = root / MANIFEST
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError("Missing release manifest")
    seen = set()
    for line in receipt.read_text(encoding="utf-8").splitlines():
        sha, _, name = line.partition("  ")
        if (
            not re.fullmatch(r"[0-9a-f]{64}", sha)
            or not valid(name)
            or name in seen
            or name == MANIFEST
        ):
            raise ValueError(f"Invalid release manifest entry {name!r}")
        path = root / name
        if path.resolve() != path or not path.is_file() or digest(path) != sha:
            raise ValueError(f"Missing or changed release file {name}")
        seen.add(name)
    wheels = root / "wheelhouse"
    if wheels.is_symlink() or not seen:
        raise ValueError("Invalid release layout")
    if wheels.exists() and any(
        p.relative_to(root).as_posix() not in seen for p in wheels.iterdir()
    ):
        raise ValueError("Unexpected file in wheelhouse")
    return len(seen)


def main():
    root = Path(__file__).resolve().parents[2]
    try:
        count = verify_files(root)
        if (root / KIT).exists() or (root / "wheelhouse").exists():
            info = json.loads((root / KIT).read_text(encoding="utf-8"))
            if (
                info["format"] != "drillbench-kit/1"
                or platform.system() != "Linux"
                or info["cpu"] != platform.machine()
                or sys.version_info[:2] != (3, 12)
                or sys.implementation.name != "cpython"
            ):
                raise ValueError(
                    f"This kit requires Linux {info['cpu']} with CPython 3.12"
                )
            print(f"Studio {info['version']} {info['commit'][:12]} on {info['cpu']}")
        print(f"Verified {count} release files")
    except (OSError, ValueError, KeyError, TypeError) as e:
        sys.exit(f"Release check failed. {e}")


if __name__ == "__main__":
    main()
