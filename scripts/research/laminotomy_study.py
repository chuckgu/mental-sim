"""Main comparison for l4-laminotomy. Eighteen hidden cases, eleven policies.

The cases are an L18 orthogonal array, so every level of every hidden factor
meets every level of the others equally often. Version 2 keeps the cases of
version 1 and adds the size of the powder and another net of struts for each, so
the two can be compared case by case. Policies that answer alike share one
episode. A different command splits them, and whoever leaves starts
again from the beginning. A report moves nothing, so a policy that reports is
scored on the spot and the others go on.
"""

from argparse import ArgumentParser
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv

from drillbench.studio import laminotomy_two as two
from drillbench.studio.laminotomy import TASK, Case, Report
from drillbench.studio.wound import Lesion

from . import laminotomy_policy as policy
from .wash_runner import digest

L18 = """
0000000 0011111 0022222 0100112 0111220 0122001 0201021 0212102 0220210
1002211 1010022 1021100 1101202 1112010 1120121 1202120 1210201 1221012
""".split()
# No open vein, one that chamber pressure hides, and one that it cannot hold.
DRY = Lesion(8.3, k=3.0e-5, vein=False)
LEVELS = (
    ("below", ("ligament", "dura")),
    ("rise_mm", (-0.9, 0.0, 0.9)),
    ("thickness_mm", (17 / 3, 6.0, 19 / 3)),
    ("lesion", (DRY, Lesion(8.3), Lesion(49.1))),
    ("r_out", (0.061, 0.143, 0.463)),
    ("offset_ms", (0, 3, 6)),
    ("powder", (two.FINER, 1.0, two.COARSER)),
)
TASKS = {TASK: "", two.TASK: ".2"}  # and what follows the number of a case


def cases(task=TASK):
    for i, row in enumerate(L18, 1):
        chosen = {name: v[int(d)] for (name, v), d in zip(LEVELS, row, strict=True)}
        label = f"c{i:02d}{TASKS[task]}"
        if task == two.TASK:
            yield label, two.Case(**chosen, net=i - 1, seed=i)
        else:
            del chosen["powder"]
            yield label, Case(**chosen, seed=i)


def policies(task=TASK):
    """Name to factory. Only the last one is told the hidden case."""
    limits = policy.LIMITS[task]
    table = {
        "stop": lambda case: policy.Stop(),
        "plan": lambda case: policy.ByPlan(),
        "force": lambda case: policy.ByForce(limits),
        "careful": lambda case: policy.Careful((), limits),
        "drained": lambda case: policy.Drained((), limits),
    }
    for rule in policy.RULES:
        table[f"no_{rule}"] = lambda case, rule=rule: policy.Careful((rule,), limits)
    table["oracle"] = policy.Oracle
    return table


def together(case, group, film=None, **settings):
    """Run policies as one while they answer alike.

    Returns the finished records and the names of those who must start again.
    `film` collects what the endoscope showed at every decision.
    """
    env = two.begin(case, **settings)
    crew = {name: make(case) for name, make in group.items()}
    done, left = {}, {}
    notes = {name: [""] for name in crew}  # each policy's own words

    def close(name, report=None):
        rows = [
            dict(row, command=dict(row["command"], note=note))
            for row, note in zip(env.trace, notes[name], strict=True)
        ]
        if report is not None:
            rows[-1]["report"] = asdict(report)
        done[name] = dict(summary=env.result(report), trace=rows, seen=list(seen))

    o, seen = env.observe(), []
    while crew and not env.done:
        if film is not None:
            film.append(o.image)
        said = {name: act(o) for name, act in crew.items()}
        seen.append(env.fingerprint())
        for name, command in said.items():
            if isinstance(command, Report):
                close(name, command)
                del crew[name]
        if not crew:
            break
        lead = said[next(iter(crew))]
        for name in list(crew):
            if (said[name].arm, said[name].water) != (lead.arm, lead.water):
                left[name] = env.time_s
                del crew[name]
            else:
                notes[name].append(said[name].note)
        o = env.step(lead)
    for name in crew:
        close(name)
    return done, left


def sources(start):
    """Project files that a module reaches by import, also from inside functions."""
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
    return found


def profile(task=TASK):
    """What a finished episode depends on. Unrelated new files do not count."""
    from drillbench.engine import wp

    files = sources(f"{__package__}.{Path(__file__).stem}")
    return dict(
        task=task,
        code=digest({k: sha256(v).hexdigest() for k, v in files.items()}),
        limits=asdict(policy.LIMITS[task]),
        warp=wp.__version__,
        device=wp.get_device().name,
    )


def develop(path, film):
    """One JPEG per decision in a plain archive, 10 pictures per second."""
    part = path.with_suffix(".part")
    quality = [cv.IMWRITE_JPEG_QUALITY, 92]
    with ZipFile(part, "w") as z:
        for k, image in enumerate(film):
            _, data = cv.imencode(".jpg", image[..., ::-1], quality)
            z.writestr(f"{k:04d}.jpg", data.tobytes())
    part.replace(path)


def record(folder, label, case, name, version, body, shared, film=None):
    body = dict(
        case=label,
        policy=name,
        profile=version,
        hidden=asdict(case),
        shared=sorted(shared),
        film=film,
        checksum=digest(body),
        **body,
    )
    path = folder / f"{label}-{name}.json"
    part = path.with_suffix(".part")
    part.write_text(json.dumps(body, allow_nan=False) + "\n")
    part.replace(path)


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


def run(folder, label, case, version, names=None, filmed=False):
    """All missing policies of one hidden case."""
    table = policies(version["task"])
    todo = [n for n in names or table if read(folder, label, n, version) is None]
    # Start with the policy that shares most of its path with others.
    first = "careful", "drained", "no_release", "no_dura", "no_clear"
    todo.sort(key=lambda n: n not in first)
    lines = []
    while todo:
        film = [] if filmed else None
        done, left = together(case, {n: table[n] for n in todo}, film)
        reel = f"{label}-{min(done)}.zip" if film else None
        if reel:
            develop(folder / reel, film)
        for name, body in done.items():
            record(folder, label, case, name, version, body, done, reel)
            s = body["summary"]
            lines.append(
                f"{label} {name:10s} {s['verdict']:16s} {s['time_s']:5.1f} s"
                f" open {s['opened_mm2']:5.1f} blind {s['blind_cutting_s']:.1f}"
                f" {'success' if s['success'] else 'harm' if s['harm'] else '-'}"
            )
        todo = [n for n in todo if n in left]
    return lines


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--task", choices=TASKS, default=TASK)
    p.add_argument("--case", nargs="*", help="labels such as c01, all by default")
    p.add_argument("--policy", nargs="*", choices=list(policies()), help="as above")
    p.add_argument("--film", action="store_true", help="keep the endoscope pictures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    version = profile(args.task)
    chosen = [(n, c) for n, c in cases(args.task) if not args.case or n in args.case]
    spawn = get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=spawn) as pool:
        jobs = [
            pool.submit(run, args.out, n, c, version, args.policy, args.film)
            for n, c in chosen
        ]
        for job in as_completed(jobs):
            print("\n".join(job.result()), flush=True)


if __name__ == "__main__":
    main()
