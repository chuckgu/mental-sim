"""Build portable, deterministic results from public action tapes.

The input is a list of participant submissions selected by the event operator.
Verification uses only canonical action requests as simulation inputs. It hashes
the remaining output as opaque bytes and never executes files in the directory.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import file_digest, sha256
from io import StringIO
import json
from pathlib import Path
import tempfile

from ..atlas import BASE
from . import VERSION
from .competition import (
    baseline_spec,
    baselines,
    clean,
    entry_spec,
    leaderboard,
    protocol,
    tasks,
    violation,
)
from .core import Runtime, check, evidence
from .jobs import execute
from .references import references

TEMPLATE = BASE / "web/studio/standings"
FORMAT = "drillbench.ranking/1"
ENGINE = None


def specs(key, entries):
    """Reserve reference labels and keep tie display independent of argv order."""
    protocol(key)
    fixed = [baseline_spec(key, agent) for agent in baselines(key)]
    people = {}
    reserved = {item["agent"].casefold() for item in fixed}
    for raw in entries:
        if not isinstance(raw, dict) or raw.get("protocol") != key:
            raise ValueError("All submissions must target the selected protocol")
        item = entry_spec(raw)
        label = item["agent"].casefold()
        if label in reserved or label in people:
            raise ValueError("Use a unique agent + version label per submission")
        people[label] = item
    return fixed + [people[s] for s in sorted(people)]


def init_worker():
    global ENGINE
    ENGINE = Runtime()


def trial(task):
    result = execute(ENGINE, task)
    result.pop("elapsed_ms")
    return result


def adjudicate(key, entries, workers):
    pilots = specs(key, entries)
    p = protocol(key)
    count = len(p["trials"])
    queue = [dict(t, slot=i) for s in pilots for i, t in enumerate(tasks(s))]
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        results = list(pool.map(trial, queue))
    studies = []
    for i, s in enumerate(pilots):
        rows = results[i * count : (i + 1) * count]
        studies.append(
            dict(
                id=evidence(s),
                spec=s,
                created=None,
                state="done",
                total=count,
                done=len(rows),
                results=rows,
            )
        )
    standings = leaderboard(studies, key)
    if len(standings) != len(studies):
        raise ValueError("A run is missing or incomplete")
    # The included controls are replayed as well. Do not mix results from
    # an incompatible build with the published reference table.
    ref = {row["agent"]: row for row in leaderboard(references(key), key)}
    if set(ref) != set(baselines(key)):
        raise ValueError("Incomplete baseline set")
    for row in standings:
        row.pop("created")
        if row["reference"]:
            baseline = ref[row["agent"]]
            if any(row[k] != baseline[k] for k in row if k not in ("rank", "id")):
                raise ValueError(
                    "Reference mismatch. Run ./studio verify --track " + key
                )
    trials = []
    by_id = {s["id"]: s for s in studies}
    for row in standings:
        for r in by_id[row["id"]]["results"]:
            m = r.get("score", {})
            error = r.get("error")
            trials.append(
                dict(
                    id=row["id"],
                    agent=row["agent"],
                    reference=bool(row["reference"]),
                    trial=r["trial"],
                    case=r["case"],
                    variant=r["variant"],
                    lag_ms=r["lag"] * 100,
                    success=False if error else clean(m),
                    adverse=None if error else violation(m),
                    error=error,
                    digest=None if error else r["project"]["paths"][0]["digest"],
                    **m,
                )
            )
    report = dict(
        format=FORMAT, version=VERSION, protocol=p, standings=standings, trials=trials
    )
    return dict(report, result_id=evidence(report)), pilots[len(baselines(key)) :]


def json_file(data):
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        + "\n"
    ).encode("utf8")


def spreadsheet(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    s = StringIO()
    w = csv.DictWriter(s, fieldnames=keys, lineterminator="\r\n")
    w.writeheader()
    for row in rows:
        w.writerow(
            {
                k: "'" + v
                if isinstance(v, str) and v.lstrip().startswith(("=", "-", "+", "@"))
                else v
                for k, v in row.items()
            }
        )
    return s.getvalue().encode("utf-8-sig")


def page(board):
    # Keep JSON out of markup and close tags. The renderer writes labels with textContent.
    data = json.dumps(
        board,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    escaped = (
        data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    )
    text = (TEMPLATE / "index.html").read_text()
    text = text.replace("/*CSS*/", (TEMPLATE / "style.css").read_text())
    text = text.replace("/*SCRIPT*/", (TEMPLATE / "board.js").read_text())
    return text.replace("{{BOARD}}", escaped).encode("utf8")


def contents(key, entries, workers):
    board, ordered = adjudicate(key, entries, workers)
    files = {
        "standings.json": json_file(board),
        "protocol.json": json_file(board["protocol"]),
        "standings.csv": spreadsheet(board["standings"]),
        "trials.csv": spreadsheet(board["trials"]),
        "index.html": page(board),
    }
    for s in ordered:
        files["submissions/" + evidence(s) + ".json"] = json_file(s)
    manifest = dict(
        format=FORMAT,
        protocol=key,
        result_id=board["result_id"],
        version=VERSION,
        files={k: sha256(b).hexdigest() for k, b in files.items()},
    )
    files["manifest.json"] = json_file(manifest)
    return board, files


def build(key, entries, folder, *, workers=4):
    target = Path(folder)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a new path: {target}")
    board, files = contents(key, entries, workers)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp) / "event"
        (root / "submissions").mkdir(parents=True)
        for name, body in files.items():
            (root / name).write_bytes(body)
        root.rename(target)
    return board


def verify(folder, *, workers=4):
    """Read canonical JSON submissions only and reproduce all files byte for byte."""
    root = Path(folder)
    check(root.is_dir() and not root.is_symlink())
    subs = root / "submissions"
    check(subs.is_dir() and not subs.is_symlink())
    paths = {}
    for path in [*root.iterdir(), *subs.iterdir()]:
        if path == subs:
            continue
        check(not path.is_symlink() and path.is_file())
        paths[path.relative_to(root).as_posix()] = path
    check(
        "manifest.json" in paths
        and paths["manifest.json"].stat().st_size <= 4 * 1024**2
    )
    raw = paths["manifest.json"].read_bytes()
    manifest = json.loads(raw)
    check(isinstance(manifest, dict) and manifest["format"] == FORMAT)
    check(
        isinstance(manifest["files"], dict)
        and paths.keys() == set(manifest["files"]) | {"manifest.json"}
    )
    entries = []
    for name, path in paths.items():
        if name == "manifest.json":
            continue
        if name.startswith("submissions/"):
            check(path.suffix == ".json" and path.stat().st_size <= 256000)
            entries.append(json.loads(path.read_bytes()))
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != manifest["files"][name]:
                raise ValueError(f"File changed: {name}")
    board, files = contents(manifest["protocol"], entries, workers)
    if files["manifest.json"] != raw:
        raise ValueError(
            "Replay differs from the submitted ranking package or Studio build"
        )
    return board
