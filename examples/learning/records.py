"""Lossless local demonstrations. Shared by Studio and the independent learner.

An episode has one PNG and one observation/action row per decision, including
the decision to submit a report. Outcomes are receipts, never training rows.
This module depends only on the Python standard library.
"""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

FORMAT = "drillbench.demos/1"
PRACTICE = "drillbench-practice/1"


def dump(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False, sort_keys=True)


def hash_file(path):
    digest = sha256()
    with path.open("rb") as source:
        for part in iter(lambda: source.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def read_manifest(folder):
    body = json.loads((Path(folder) / "manifest.json").read_text())
    if body["format"] != FORMAT or len(set(body["episodes"])) != len(body["episodes"]):
        raise ValueError("Unsupported or duplicate demonstration records")
    for name in body["episodes"]:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Invalid local episode name")
    return body


@contextmanager
def atomic(path):
    # The final name becomes visible only after the complete file is closed.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def prepare(folder, spec):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    if path.exists():
        if dump(read_manifest(folder)) != dump(spec):
            raise ValueError("This folder holds a different draw, policy or simulator")
    elif any(folder.iterdir()):
        raise ValueError("Choose an empty directory for new demonstrations")
    else:
        with atomic(path) as temp:
            temp.write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    for sub in ("episodes", "outcomes"):
        (folder / sub).mkdir(exist_ok=True)


def episode(folder, name):
    return folder / "episodes" / (name + ".zip")


def outcome(folder, name):
    return folder / "outcomes" / (name + ".json")


def finished(folder, name):
    path = outcome(folder, name)
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if row["episode"] != name or hash_file(episode(folder, name)) != row["sha256"]:
        raise ValueError(f"Episode {name} has changed")
    return row


@contextmanager
def writer(folder, name):
    """Append (observation, action, PNG) in order. Zip timestamps are fixed."""
    rows = []
    with atomic(episode(folder, name)) as temp, ZipFile(temp, "w") as images:

        def add(observation, action, png):
            images.writestr(ZipInfo(f"{len(rows):05d}.png"), png)
            rows.append(dump(dict(obs=observation, action=action)) + "\n")

        yield add
        if not rows:
            raise ValueError("A demonstration must contain a decision")
        images.writestr(
            ZipInfo("frames.jsonl"), "".join(rows), compress_type=ZIP_DEFLATED
        )


def receipt(folder, name, count, verdict):
    row = dict(
        episode=name,
        sha256=hash_file(episode(folder, name)),
        decisions=count,
        **verdict,
    )
    with atomic(outcome(folder, name)) as temp:
        temp.write_text(dump(row) + "\n")
    return row


def decisions(folder, name):
    """Read only what went over the policy boundary, without extracting files."""
    note = finished(folder, name)
    if not note:
        raise ValueError(f"Unfinished demonstration {name}")
    with ZipFile(episode(folder, name)) as images, images.open("frames.jsonl") as rows:
        count = 0
        for number, line in enumerate(rows):
            frame = json.loads(line)
            if set(frame) != {"obs", "action"}:
                raise ValueError("Unexpected fields in demonstration")
            yield frame["obs"], frame["action"], images.read(f"{number:05d}.png")
            count += 1
        if count != note["decisions"] or not count:
            raise ValueError(f"Wrong decision count in {name}")
