"""Main comparison for l4-flavectomy. Every policy meets every patient.

Two patients in three have a band between the dura and the ligament. All that is hidden
is spread evenly over its range, each quantity on its own. Policies that answer alike
share one episode. Where their commands part, each side goes on from a copy of that
moment. It needs no graphics card.
"""

from argparse import ArgumentParser
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import platform

import numpy as np
import scipy

from drillbench.studio.flavectomy import TASK, Case, Flavectomy, Report
from drillbench.studio.flavectomy_film import pack, still
from drillbench.studio.flavectomy_rules import measure
from drillbench.studio.rongeur import Band

from . import flavectomy_policy as policy

# Lowest and highest value. Nobody has measured the band, nor how the ligament lifts.
HIDDEN = dict(
    side_mm=(-1.0, 1.0),
    height_mm=(-0.5, 0.5),
    tear_n_mm=(0.7, 1.8),
    liquor_cm=(8.0, 20.0),
    water_share=(-0.12, 0.12),
    area_mm2=(60.0, 150.0),
    gap_mm=(0.6, 1.6),
    hold_n_mm2=(0.1, 1.0),
)
BAND = dict(
    at_mm=(-4.0, 4.0),
    wide_mm=(1.0, 3.0),
    x_mm=(-1.0, 1.0),
    long_mm=(0.3, 2.0),
    stiff=(0.1, 10.0),
    strong=(0.1, 3.0),
)
TENFOLD = "stiff", "strong", "hold_n_mm2"  # spread evenly over the powers of ten
ZERO_N = 0.02  # by which the force sensor may be off
SPLITS = dict(practice=("p", 9, 1), evaluation=("c", 18, 2))  # label, patients, draw
MARK = ".f"  # ends every label, as `.2` ends those of the second laminotomy


def spread(random, ranges, n):
    """One value from each of `n` equal parts of every range, in random order."""
    out = {}
    for name, ends in ranges.items():
        share = (random.permutation(n) + random.random(n)) / n
        if name in TENFOLD:
            low, high = np.log(ends)
            out[name] = np.exp(low + share * (high - low))
        else:
            out[name] = ends[0] + share * (ends[1] - ends[0])
    return [{k: round(float(v[i]), 3) for k, v in out.items()} for i in range(n)]


def patients(split):
    """Label and hidden case. Every third patient has no band."""
    mark, n, draw = SPLITS[split]
    random = np.random.default_rng([2027, draw])
    bands = iter(spread(random, BAND, n - n // 3))
    zero = np.round(random.uniform(-ZERO_N, ZERO_N, (n, 3)), 4)
    for k, hidden in enumerate(spread(random, HIDDEN, n), 1):
        band = Band(**next(bands)) if k % 3 else None
        off = tuple(map(float, zero[k - 1]))
        seed = 100 * draw + k
        yield f"{mark}{k:02d}{MARK}", Case(**hidden, band=band, zero_n=off, seed=seed)


def deed(command):
    """What a command does, without the policy's own words about it."""
    return command.velocity_mm_s, command.close, command.water_cm


def courses(case, group):
    """Every distinct course of events under these policies, as record and film."""
    env = Flavectomy(case)
    crew = {name: make(case) for name, make in group.items()}
    notes = {name: [] for name in crew}  # each policy's own words
    seen, stills, waiting, o = [], [], [], env.observe()

    def close(name, report=None):
        rows = [
            dict(row, command=dict(row["command"], note=note))
            for row, note in zip(env.trace, notes[name], strict=True)
        ]
        summary = env.result(report) | dict(directives=measure(rows))
        body = dict(summary=summary, trace=rows, seen=list(seen))
        return body, [*stills, still(env)][: len(rows) + 1]  # with the last moment

    while True:
        done = {}
        while crew and not env.done:
            said = {name: act(o) for name, act in crew.items()}
            seen.append(env.fingerprint())
            stills.append(still(env))
            sides = {}
            for name, answer in said.items():
                if isinstance(answer, Report):
                    done[name] = close(name, answer)
                else:
                    notes[name].append(answer.note)
                    sides.setdefault(deed(answer), {})[name] = crew[name]
            crew, *others = sides.values() or [{}]
            for side in others:
                here = deepcopy(env, {id(env.view): env.view})
                waiting.append((here, side, said, list(seen), list(stills)))
            if crew:
                o = env.step(said[next(iter(crew))])
        done.update({name: close(name) for name in crew})
        yield done, lambda reel, env=env: pack(env, reel)
        if not waiting:
            return
        env, crew, said, seen, stills = waiting.pop()
        o = env.step(said[next(iter(crew))])


def sources(start):
    """Project files that a module reaches by import, and what they compile."""
    root = Path(__file__).resolve().parents[2]
    todo, found = [start], {}
    while todo:
        name = todo.pop()
        path = root.joinpath(*name.split("."))
        package = path.is_dir()
        path = path / "__init__.py" if package else path.with_suffix(".py")
        if name in found or not path.is_file():
            continue
        found[name] = path.read_bytes()
        todo.append(name.rpartition(".")[0])
        home = name.split(".")[: None if package else -1]
        for node in ast.walk(ast.parse(found[name])):
            if isinstance(node, ast.Import):
                todo += [x.name for x in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = home[: len(home) + 1 - node.level] if node.level else []
                base = ".".join([*base, *filter(None, [node.module])])
                todo += [base, *(f"{base}.{x.name}" for x in node.names)]
            elif isinstance(node, ast.Call) and node.args:
                if getattr(node.func, "id", None) == "library":
                    source = f"{node.args[0].value}.cpp"
                    found[source] = (path.parent / source).read_bytes()
    return found


def digest(body):
    return sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def profile():
    """What a finished episode depends on. Unrelated new files do not count."""
    files = sources(f"{__package__}.{Path(__file__).stem}")
    return dict(
        task=TASK,
        code=digest({k: sha256(v).hexdigest() for k, v in files.items()}),
        limits=asdict(policy.Limits()),
        numpy=np.__version__,
        scipy=scipy.__version__,
        machine=platform.machine(),
    )


def keep(path, data):
    """A file is there as a whole or not at all."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def record(folder, label, case, name, version, body, shared, film):
    body = dict(
        case=label,
        policy=name,
        profile=version,
        hidden=asdict(case),
        shared=sorted(shared),
        checksum=digest(body),
        film=sha256(film).hexdigest(),
        **body,
    )
    keep(folder / f"{label}-{name}.film", film)
    text = json.dumps(body, allow_nan=False) + "\n"
    keep(folder / f"{label}-{name}.json", text.encode())


def read(folder, label, name, version):
    path = folder / f"{label}-{name}.json"
    if not path.is_file():
        return None
    r = json.loads(path.read_text())
    if r["profile"] != version or r["checksum"] != digest(
        {k: r[k] for k in ("summary", "trace", "seen")}
    ):
        raise ValueError(f"{path.name} comes from other code or was changed")
    return r


def run(folder, label, case, version, names=None):
    """All missing policies of one patient."""
    table = policy.policies()
    todo = [n for n in names or table if read(folder, label, n, version) is None]
    lines = []
    for done, develop in courses(case, {n: table[n] for n in todo}) if todo else ():
        for name, (body, reel) in done.items():
            record(folder, label, case, name, version, body, done, develop(reel))
            s = body["summary"]
            broken = [k for k, v in s["directives"].items() if v["broken"]]
            lines.append(
                f"{label} {name:10s} {s['verdict']:12s} {s['time_s']:5.1f} s"
                f" left {s['left_mm']:5.2f} mm, broke {', '.join(broken) or 'no rule'}"
            )
    return lines


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--split", choices=SPLITS, default="practice")
    p.add_argument("--case", nargs="*", help="labels such as c01.f, or all")
    p.add_argument("--policy", nargs="*", choices=policy.policies(), help="as above")
    args = p.parse_args()
    cases = dict(patients(args.split))
    if unknown := sorted(set(args.case or ()) - set(cases)):
        p.error(f"no case {', '.join(unknown)} in {args.split}")
    chosen = [(n, cases[n]) for n in args.case or cases]
    args.folder.mkdir(parents=True, exist_ok=True)
    version = profile()
    spawn = get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=spawn) as pool:
        jobs = [
            pool.submit(run, args.folder, label, case, version, args.policy)
            for label, case in chosen
        ]
        for job in as_completed(jobs):
            print("\n".join(job.result()), flush=True)


if __name__ == "__main__":
    main()
