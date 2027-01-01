"""The opened round of the ligament task once more, with the code of today.

A round keeps the verdicts of its sealed code. Where that code was wrong, this tells how
the operations end now. Every policy decides anew at each step. It needs no graphics
card. See "2회의 순위" in EXAM.md.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path

from drillbench.exam import rounds

from .flavectomy_editions import EDITIONS, PUBLISHED

FORMAT = "drillbench.flavectomy-recount/1"
TABLE = PUBLISHED / "flavectomy-2.json"
# What the reference policies note on the way under the ligament and at a bite.
IN, FURTHER = "slide in", "a little further"
PULLS = "bite here · it pulls", "bite here · a band pulls"
ENDS = "verdict", "success", "harm"


def changed(old, new):
    """Of every line that ends otherwise: whose it is, and what it should have said."""
    now = {(x["case"], x["policy"]): x for x in new}
    for x in old:
        y = now.get((x["case"], x["policy"]), x)
        if other := {k: y[k] for k in ENDS if x[k] != y[k]}:
            yield dict({k: x[k] for k in ("record", "case", "policy")}, changed=other)


def pulled(trace):
    """Bites taken while something pulled at the punch: `felt` where the force had
    stopped it, `forced` a little further on because every other row pulled too."""
    out, further = dict(felt=0, forced=0), False
    for x in trace:
        note = x["command"]["note"]
        further = note == FURTHER or further and note != IN
        if "bite_mm" in x and (further or note in PULLS):
            out["forced" if further else "felt"] += 1
    return out


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="for the new records")
    p.add_argument("--out", type=Path, help="table of all operations, with their bites")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--case", nargs="*", help="labels such as x47.f2, or all")
    p.add_argument("--policy", nargs="*", help="as above")
    args = p.parse_args()
    body = json.loads(TABLE.read_text())
    kit = EDITIONS[body["task"]]
    cases, version = kit.split("round"), kit.study.profile()
    lines = [
        x
        for x in body["episodes"]
        if x["case"] in (args.case or cases)
        and x["policy"] in (args.policy or kit.study.policy.policies())
    ]
    if not lines:
        p.error("the round has no such operation")
    crews = {}
    for x in lines:
        crews.setdefault(x["case"], []).append(x["policy"])
    args.folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = {
            pool.submit(kit.study.run, args.folder, k, cases[k], version, v): k
            for k, v in crews.items()
        }
        for job in as_completed(jobs):
            print(jobs[job], *job.result(), sep="\n  ", flush=True)
    new, last = [], []
    for x in lines:
        record = kit.read(args.folder, x["case"], x["policy"], version)
        new.append(json.loads(json.dumps(kit.episode(record))))
        last.append(pulled(record["trace"]))
    same = sum(x == y for x, y in zip(lines, new, strict=True))
    wrong = list(changed(lines, new))
    (args.folder / "corrected.json").write_text(json.dumps(wrong, indent=1) + "\n")
    if args.out:
        told = [x | y for x, y in zip(new, last, strict=True)]
        again = dict(format=FORMAT, seal=body["seal"], profile=version, episodes=told)
        args.out.write_text(json.dumps(again, separators=(",", ":")) + "\n")
    print(f"\n{same} of {len(lines)} operations are the same bit for bit")
    print(f"{len(wrong)} end otherwise")
    now = {(x["case"], x["policy"]): x for x in new}
    for x in lines:
        y = now[x["case"], x["policy"]]
        if x != y:
            print(
                f"{x['case']} {x['policy']}: {x['verdict']} at {x['time_s']:.1f} s,"
                f" now {y['verdict']} at {y['time_s']:.1f} s"
            )
    every = [now.get((x["case"], x["policy"]), x) for x in body["episodes"]]
    ranks = rounds.standings(every, body["lost"], body["patients"])
    print("\n" + rounds.markdown(ranks, body["patients"]))


if __name__ == "__main__":
    main()
