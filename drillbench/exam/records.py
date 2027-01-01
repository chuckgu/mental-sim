"""Storage shared by the simulator tasks.

An episode holds a summary, a trace and the task's own JSON value for `seen`.
Only the task knows how to interpret these or which signals to compare on replay.
A film is optional. Neither image codecs nor a device are needed to read a record.
"""

import ast
from dataclasses import asdict, is_dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def sources(start, *, root=None):
    """Follow local imports and library('name') C++ builds without loading them."""
    root = Path(__file__).resolve().parents[2] if root is None else root
    todo, found = [start], {}
    while todo:
        name = todo.pop()
        if not name or name in found:
            continue
        path = root.joinpath(*name.split("."))
        package = path.is_dir()
        path = path / "__init__.py" if package else path.with_suffix(".py")
        if not path.is_file():
            continue
        found[name] = path.read_bytes()
        todo.append(name.rpartition(".")[0])
        home = name.split(".")[: None if package else -1]
        for node in ast.walk(ast.parse(found[name])):
            if isinstance(node, ast.Import):
                todo.extend(x.name for x in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = home[: len(home) + 1 - node.level] if node.level else []
                base = ".".join([*base, *filter(None, [node.module])])
                todo.extend([base, *(f"{base}.{x.name}" for x in node.names)])
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "library"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                source = path.with_name(node.args[0].value + ".cpp")
                found[source.relative_to(root).as_posix()] = source.read_bytes()
    return found


def code(start, *, root=None):
    """Fingerprint one implementation and the shared files it actually imports."""
    files = sources(start, root=root)
    if start not in files:
        raise ValueError(f"No source for {start}")
    return digest({name: sha256(data).hexdigest() for name, data in files.items()})


def develop(path, film):
    """One JPEG per decision. Import the encoder only for tasks with a camera."""
    import cv2 as cv

    part = path.with_suffix(".part")
    quality = [cv.IMWRITE_JPEG_QUALITY, 92]
    with ZipFile(part, "w") as z:
        for i, rgb in enumerate(film):
            ok, data = cv.imencode(".jpg", rgb[:, :, ::-1], quality)
            if not ok:
                raise ValueError("Could not encode the picture")
            z.writestr(f"{i:04d}.jpg", data.tobytes())
    part.replace(path)


def parameters(case):
    """A patient may be a dataclass or a task-defined mapping."""
    return asdict(case) if is_dataclass(case) else case


def keep(path, data):
    """Publish a file only when all its bytes have been written."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def record(folder, label, case, name, version, body, shared, film=None):
    """Publish only complete episodes, with a checksum independent of the film."""
    if body.keys() != {"summary", "trace", "seen"}:
        raise ValueError("Expected summary, trace and seen")
    base = f"{label}-{name}"
    # A task can store its own replay state as bytes instead of a camera reel.
    if isinstance(film, bytes):
        keep(folder / f"{base}.film", film)
        film = sha256(film).hexdigest()
    result = dict(
        case=label,
        policy=name,
        profile=version,
        hidden=parameters(case),
        shared=sorted(shared),
        film=film,
        checksum=digest(body),
        **body,
    )
    keep(folder / f"{base}.json", (json.dumps(result, allow_nan=False) + "\n").encode())


def group(folder, label, case, version, done, film=None):
    """Policies sharing a trajectory keep separate reports and at most one film."""
    reel = f"{label}-{min(done)}.zip" if film else None
    if reel:
        develop(folder / reel, film)
    for name, body in done.items():
        record(folder, label, case, name, version, body, done, reel)


def verify(record):
    task = record.get("profile", {}).get("task")
    if task is not None and record["summary"].get("task", task) != task:
        raise ValueError("The summary and profile refer to different tasks")
    body = {k: record[k] for k in ("summary", "trace", "seen")}
    if record["checksum"] != digest(body):
        raise ValueError(
            f"{record['case']}-{record['policy']} was changed after the run"
        )


def read(folder, label, name, version):
    path = folder / f"{label}-{name}.json"
    if not path.is_file():
        return None
    r = json.loads(path.read_text())
    if (r["case"], r["policy"], r["profile"]) != (label, name, version):
        raise ValueError(f"{path.name} comes from other code or was changed")
    verify(r)
    return r


def steps(trace, seen):
    """The command, measurement and signal comparison used across code revisions."""
    return digest(dict(trace=trace, seen=seen))[:16]


def judged(record, judge, *, rejudge=False):
    """Verify the original record even when explicitly scoring with a later referee."""
    verify(record)
    facts = record["summary"]
    again = judge(facts, record["trace"])
    if not rejudge and any(facts[k] != v for k, v in again.items()):
        raise ValueError(
            f"{record['case']}-{record['policy']} does not lead to its own verdict"
        )
    return facts | again


def finished(folder, order, episode):
    """Find the submitted part of an ordered comparison and its common profile."""
    lines, version = {}, None
    for key in order:
        path = folder / f"{key}.json"
        if path.is_file():
            record = json.loads(path.read_text())
            if f"{record['case']}-{record['policy']}" != key:
                raise ValueError(
                    f"{path.name} belongs to a different patient or policy"
                )
            if version is not None and record["profile"] != version:
                raise ValueError("Episodes come from different versions of the code")
            version = record["profile"]
            lines[key] = episode(record)
    return lines, version


def collect(folder, labels, names, episode, older=None):
    """An older run can fill gaps only after exact agreement on every shared episode."""
    names = tuple(names)
    order = [f"{c}-{name}" for c in labels for name in names]
    lines, version = finished(folder, order, episode)
    origin = dict(profile=version)
    if older:
        before, then = finished(older, order, episode)
        both = sorted(before.keys() & lines)
        if not both or any(before[k]["steps"] != lines[k]["steps"] for k in both):
            raise ValueError("The older code did not do the same")
        only = sorted(before.keys() - lines)
        origin["repeated"] = [dict(profile=then, episodes=both)]
        origin["older"] = dict(profile=then, episodes=only)
        lines = before | lines
    if missing := [k for k in order if k not in lines]:
        raise FileNotFoundError(f"Not finished: {', '.join(missing)}")
    return [lines[k] for k in order], origin


def rejudged(table, folders, episode, summarise):
    """Rescore the original trajectories. Reject substitutes from a different run."""
    lines = []
    for x in table["episodes"]:
        name = f"{x['case']}-{x['policy']}.json"
        path = next((p for f in folders if (p := f / name).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"No record of {name}")
        line = episode(json.loads(path.read_text()), rejudge=True)
        if any(line[k] != x[k] for k in ("case", "policy", "steps")):
            raise ValueError(f"{name} holds another episode")
        lines.append(line)
    return dict(table, policies=summarise(lines), episodes=lines)


def spread(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return dict(median=float(median(values)), low=min(values), high=max(values))
