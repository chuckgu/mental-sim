"""Main comparison for l4-laminotomy. Every policy meets every hidden case.

The eighteen cases are an L18 orthogonal array, so every level of every hidden
factor meets every level of the others equally often. Version 2 keeps the cases
of version 1 and adds the size of the powder and another net of struts for each,
and version 4 lets those patients breathe, so they can be compared case by case.
Version 3 has fifteen of its own. Policies that answer alike share one episode.
Where their commands part, one side goes on and the other returns to that moment
later. A report moves nothing, so a policy that reports is scored on the spot and
the others go on.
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

from drillbench.studio import laminotomy_four as four
from drillbench.studio import laminotomy_three as three
from drillbench.studio import laminotomy_two as two
from drillbench.studio.branch import Moment
from drillbench.studio.laminotomies import begin
from drillbench.studio.laminotomy import TASK, Case, Report
from drillbench.studio.wound import Lesion

from . import laminotomy_policy as policy
from . import laminotomy_riding as riding
from . import laminotomy_sealing as sealing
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
# Version 3 asks what is done about a bleed, so there is ligament below and most
# cases bleed hard. Digits: strength of the film, where the vein lies along the
# groove and how deep, height, thickness, portal, phase, powder. Every level meets
# every strength once, and no two factors run together.
STRONG = """
00000002 01112111 02221220
12102202 10211011 11020120
21222012 22001121 20110200
""".split()
WEAK = "00120110 11201221 22012002".split()
QUIET = "02101020 10212101 21020212".split()
PLACES = (
    ("hold_mmhg", (50.0, 90.0, 150.0)),
    ("along", (-1.0, 1 / 3, 5 / 3)),
    ("deep", (-13 / 6, -19 / 6, -23 / 6)),
    *(LEVELS[k] for k in (1, 2, 4, 5, 6)),
)
# Version 4 lets the patients of version 2 breathe. Digits: size of the breath,
# when the marker gets lost, stiffness, period. Every size meets every loss once
# above ligament and once above dura, and is even over all factors of version 2.
# The loss is even over all but the height of the bone.
BREATHS = """
0112 1101 2110 2201 0210 1202 2000 0002 1011
0001 1010 2012 1102 2111 0100 1210 2202 0211
""".split()
BREATHING = (
    ("breath_mm", (0.65, 1.1, 1.5)),
    ("lost", four.LOST),
    ("support_n_mm", (5.0, 9.27)),
    ("period_s", (4.6, 5.0, 5.5)),
)
# After the number of a case.
TASKS = {TASK: "", two.TASK: ".2", three.TASK: ".3", four.TASK: ".4"}


def waxed():
    """The hidden cases of version 3."""
    rows = [(Lesion(49.1), r) for r in STRONG]
    rows += [(Lesion(8.3), r) for r in WEAK] + [(DRY, r) for r in QUIET]
    for i, (lesion, row) in enumerate(rows, 1):
        chosen = {name: v[int(d)] for (name, v), d in zip(PLACES, row, strict=True)}
        vein = chosen.pop("along"), chosen.pop("deep")
        more = dict(lesion=lesion, vein_mm=vein, net=i - 1, seed=200 + i)
        yield f"c{i:02d}{TASKS[three.TASK]}", three.Case(**chosen, **more)


def cases(task=TASK):
    if task == three.TASK:
        yield from waxed()
        return
    for i, row in enumerate(L18, 1):
        chosen = {name: v[int(d)] for (name, v), d in zip(LEVELS, row, strict=True)}
        label = f"c{i:02d}{TASKS[task]}"
        if task == two.TASK:
            yield label, two.Case(**chosen, net=i - 1, seed=i)
        elif task == four.TASK:
            for (name, v), d in zip(BREATHING, BREATHS[i - 1], strict=True):
                chosen[name] = v[int(d)]
            # Where in the breath the robot begins, spread evenly.
            at = round(0.381966 * i % 1.0, 3)
            yield label, four.Case(**chosen, breath_at=at, net=i - 1, seed=i)
        else:
            del chosen["powder"]
            yield label, Case(**chosen, seed=i)


def policies(task=TASK):
    """Name to factory. Only the last one is told the hidden case."""
    limits = policy.LIMITS[task]
    if task == three.TASK:
        return sealing.policies(limits)
    if task == four.TASK:
        return riding.policies(limits)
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


def later(task=TASK):
    """Policies that owe something to the results of the evaluation. They have no
    place in it and are judged in rounds, on patients that were drawn afterwards."""
    return riding.later(policy.LIMITS[task]) if task == four.TASK else {}


def everyone():
    """Names of the policies of all versions."""
    tables = [table(task) for task in TASKS for table in (policies, later)]
    return list(dict.fromkeys(name for table in tables for name in table))


def deed(command):
    """What a command does, without the policy's own words about it."""
    return command.arm, command.water, getattr(command, "wax", False)


def courses(case, group, filmed=False, **settings):
    """Every distinct course of events under these policies.

    They run as one while they answer alike. Yields the finished records by
    policy, and with `filmed` what the endoscope showed at every decision.
    """
    if not group:
        return
    env = begin(case, **settings)
    crew = {name: make(case) for name, make in group.items()}
    notes = {name: [""] for name in crew}  # each policy's own words
    film, seen, waiting, o = [], [], [], env.observe()

    def close(name, report=None):
        rows = [
            dict(row, command=dict(row["command"], note=note))
            for row, note in zip(env.trace, notes[name], strict=True)
        ]
        if report is not None:
            rows[-1]["report"] = asdict(report)
        return dict(summary=env.result(report), trace=rows, seen=list(seen))

    while True:
        done = {}
        while crew and not env.done:
            if filmed:
                film.append(o.image)
            said = {name: act(o) for name, act in crew.items()}
            seen.append(env.fingerprint())
            sides = {}
            for name, answer in said.items():
                if isinstance(answer, Report):
                    done[name] = close(name, answer)
                else:
                    notes[name].append(answer.note)
                    sides.setdefault(deed(answer), {})[name] = crew[name]
            crew, *others = sides.values() or [{}]
            if others:
                here = Moment(env)
                waiting += [(here, side, said, len(seen)) for side in others]
            if crew:
                o = env.step(said[next(iter(crew))])
        done.update({name: close(name) for name in crew})
        yield done, list(film)
        if not waiting:
            return
        here, crew, said, decisions = waiting.pop()
        here.back()
        del here, seen[decisions:], film[decisions:]
        o = env.step(said[next(iter(crew))])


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
    names = names or list(table)
    table |= later(version["task"])
    todo = [n for n in names if read(folder, label, n, version) is None]
    lines = []
    for done, film in courses(case, {n: table[n] for n in todo}, filmed):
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
    return lines


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--task", choices=TASKS, default=TASK)
    p.add_argument("--case", nargs="*", help="labels such as c01, all by default")
    p.add_argument("--policy", nargs="*", choices=everyone(), help="as above")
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
