"""Build reproducible, local research kits from a reviewed source commit.

Run as python3.12 -m release.research.build from a Studio source checkout.
"""

import argparse
import email
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tarfile
import tempfile
from zipfile import ZipFile

from .check import KIT, MANIFEST, digest, valid

ROOT = Path(__file__).resolve().parents[2]
LOCK = "release/research/linux-cp312.lock"


def normalized(name):
    return re.sub(r"[-_.]+", "-", name.lower())


def inventory(lock, folder, cpu):
    """Match each binary to a pin in the selected source commit."""
    pins = {}
    for line in lock.splitlines():
        if not line or line.startswith("#"):
            continue
        key, *hashes = line.split()
        pins[key] = {h.removeprefix("--hash=sha256:") for h in hashes}
    entries = []
    for path in sorted(folder.glob("*.whl")):
        name, version, *_, machine = path.name[:-4].split("-")
        key = normalized(name) + "==" + version
        if (
            path.is_symlink()
            or not valid(path.name)
            or not all(
                tag == "any" or tag.endswith("_" + cpu) for tag in machine.split(".")
            )
        ):
            raise ValueError(f"Unexpected wheel for {cpu} {path.name}")
        sha = digest(path)
        if sha not in pins.pop(key, set()):
            raise ValueError(f"Unpinned or duplicate wheel {path.name}")
        with ZipFile(path) as z:
            (meta,) = [p for p in z.namelist() if p.endswith(".dist-info/METADATA")]
            info = email.message_from_bytes(z.read(meta))
            if normalized(info["Name"]) + "==" + info["Version"] != key:
                raise ValueError(f"Unexpected METADATA in {path.name}")
            notices = sorted(
                p
                for p in z.namelist()
                if p.startswith(meta.removesuffix("METADATA"))
                and not p.endswith("/")
                and re.search("license|copying|copyright|notice", p, re.I)
            )
            if not notices:
                raise ValueError(f"No bundled license notice in {path.name}")
            license_id = info.get("License-Expression") or info.get("License", "")
            entries.append(
                dict(
                    name=info["Name"],
                    version=version,
                    filename=path.name,
                    sha256=sha,
                    notices=notices,
                    license=license_id
                    if 0 < len(license_id) < 100 and "\n" not in license_id
                    else "See notices",
                )
            )
    if pins or not entries:
        raise ValueError(f"Missing wheels {sorted(pins)}")
    return entries


def derived(catalog, root):
    """Only accept the exact public pairs named in both manifests."""
    pins = json.loads(catalog["assets/studio/fixtures.json"])
    result = {}
    for folder in ["assets/v9", "assets/v10"]:
        manifest = json.loads(catalog[f"{folder}/verSe.json"])
        cases = set()
        for key in manifest:
            match = re.search(r"/verse(\d{3})/verse\1\.nii\.gz$", key)
            if match:
                cases.add(match[1])
        for code in sorted(cases):
            for suffix in (".npz", "_outer.npz"):
                name = code + suffix
                filename = f"{folder}/{name}"
                path = root / filename
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or digest(path) != pins.pop(name, None)
                ):
                    raise ValueError(
                        f"Prepare the pinned public input {filename} before packing"
                    )
                result[filename] = path
    if pins or not result:
        raise ValueError("Incomplete public input inventory")
    return result


def archive(target, prefix, files):
    if not valid(prefix) or MANIFEST in files or not all(valid(k) for k in files):
        raise ValueError("Unsafe archive paths")
    with (
        target.open("xb") as f,
        gzip.GzipFile(
            filename="", fileobj=f, mtime=0, mode="wb", compresslevel=2
        ) as gz,
        tarfile.open(mode="w|", fileobj=gz, format=tarfile.PAX_FORMAT) as tar,
    ):

        def add(name, blob):
            meta = tarfile.TarInfo(prefix + "/" + name)
            meta.mode = 0o755 if name in {"studio", "scripts/studio.sh"} else 0o644
            meta.size = len(blob)
            tar.addfile(meta, io.BytesIO(blob))

        receipt = []
        for name, value in sorted(files.items()):
            blob = value if isinstance(value, bytes) else value.read_bytes()
            add(name, blob)
            receipt.append(f"{hashlib.sha256(blob).hexdigest()}  {name}\n")
        add(MANIFEST, "".join(receipt).encode())


def source():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    sha = git("rev-parse", "HEAD").decode().strip()
    data = git("archive", "--format=tar", sha)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar:
            if member.isdir():
                continue
            if not member.isfile() or not valid(member.name):
                raise ValueError(f"Unsupported source entry {member.name}")
            files[member.name] = tar.extractfile(member).read()
    return sha, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/studio-research")
    parser.add_argument(
        "--wheels",
        type=Path,
        help="Directory containing exactly the pinned wheels for one CPU",
    )
    parser.add_argument(
        "--cpu", choices=["aarch64", "x86_64"], default=platform.machine()
    )
    args = parser.parse_args()
    sha, files = source()
    version = re.search(
        r'^VERSION = "([0-9.a-z-]+)"$',
        files["drillbench/studio/__init__.py"].decode(),
        re.M,
    )[1]
    kind = "source"
    if args.wheels:
        if args.cpu not in ("aarch64", "x86_64"):
            parser.error("Select a supported target CPU")
        entries = inventory(files[LOCK].decode(), args.wheels, args.cpu)
        pairs = derived(files, ROOT)
        files.update(pairs)
        for item in entries:
            filename = item["filename"]
            files["wheelhouse/" + filename] = args.wheels / filename
        info = dict(
            format="drillbench-kit/1",
            commit=sha,
            version=version,
            cpu=args.cpu,
            python="cp312",
            wheels=entries,
            fixtures=sorted(pairs),
        )
        files[KIT] = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode()
        kind = f"linux-{args.cpu}-cp312"
    name = f"DrillBench-{version}-{sha[:10]}-{kind}"
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / (name + ".tar.gz")
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        packed = Path(work) / target.name
        archive(packed, name, files)
        receipts = digest(packed) + "  " + target.name + "\n"
        sidecar = Path(work) / (target.name + ".sha256")
        sidecar.write_text(receipts, encoding="utf-8")
        for path in (packed, sidecar):
            dest = args.out / path.name
            if dest.exists():
                if dest.is_symlink() or digest(dest) != digest(path):
                    raise ValueError(f"Conflicting release file {dest}")
            else:
                os.link(path, dest)
        print(receipts.strip())
        print(f"Verified {len(files)} entries, {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
