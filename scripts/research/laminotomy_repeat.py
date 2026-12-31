"""Does the code at hand still compute the published episodes of l4-laminotomy?

The table keeps a digest of every command, measurement and signal, so an episode
can be run again and compared bit for bit without the old record. With `--note`
the table then lists this state of the code. The evaluation page treats results
computed with it like the published ones.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

from drillbench.studio.evaluation import SETS

from . import laminotomy_report as report
from . import laminotomy_study as study

# Hidden bleeding, dura under the bone, and a policy that cuts without looking.
SAMPLE = ("c02-careful", "c10-careful", "c01-force")


def sample(table):
    task = table["task"]
    names = [name.replace("-", study.TASKS[task] + "-") for name in SAMPLE]
    if "careful" in study.policies(task):
        return names
    return [name.replace("careful", "follow") for name in names]


def published(table):
    return {f"{x['case']}-{x['policy']}": x["steps"] for x in table["episodes"]}


def again(name, task):
    """The digest of an episode, computed with the code at hand."""
    label, _, policy = name.partition("-")
    make = study.policies(task)[policy]
    # With a film every picture is drawn and enters the digest, as it did then.
    case = dict(study.cases(task))[label]
    done, _ = next(study.courses(case, {policy: make}, True))
    return report.steps(done[policy])


def compare(table, found):
    """Names of the episodes that came out differently."""
    known = published(table)
    return [name for name, value in found.items() if value != known[name]]


def note(table, found, version):
    """The table with this state of the code added, if the whole sample agrees."""
    if set(sample(table)) - set(found) or compare(table, found):
        raise ValueError("Repeat the whole sample first, without a difference")
    old = [x for x in table.get("repeated", []) if x["profile"] != version]
    if version != table["profile"]:
        old.append(dict(profile=version, episodes=sorted(found)))
    return dict(table, repeated=old)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("episode", nargs="*", help="such as c02-careful")
    p.add_argument("--table", type=Path, default=SETS["evaluation"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--note", action="store_true", help="list this code in the table")
    args = p.parse_args()
    table = json.loads(args.table.read_text())
    names = args.episode or sample(table)
    if set(names) - set(published(table)):
        p.error("Choose episodes of the table")
    task = table["task"]
    version = study.profile(task)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        found = dict(zip(names, pool.map(again, names, [task] * len(names))))
    differ = compare(table, found)
    for name in names:
        print(name, "differs" if name in differ else "same")
    if args.note:
        body = json.dumps(note(table, found, version), indent=1, allow_nan=False)
        args.table.write_text(body + "\n")
    raise SystemExit(bool(differ))


if __name__ == "__main__":
    main()
