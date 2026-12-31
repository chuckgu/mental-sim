"""Tables for l4-laminotomy from the finished episodes.

Every verdict and every instruction is judged again from the stored record.
The published file holds one line of measurements per episode. Command
histories and observation digests stay in the working folder.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from drillbench.studio.bleed import PERIOD_US
from drillbench.studio.laminotomies import TASKS
from drillbench.studio.laminotomy import TASK, TURNING_RPM

from . import laminotomy_study as study
from .wash_runner import digest

FACTS = (
    "verdict",
    "success",
    "harm",
    "missed_bleed",
    "false_bleed",
    "unchecked_bleed",
    "report",
    "contact",
    "time_s",
    "through_s",
    "opened_mm2",
    "deepest_mm",
    "removed_mm3",
    "peak_n",
    "blind_cutting_s",
    "blood_ml",
    "latent_bleed_ml_min",
    "max_pressure_mmhg",
    "pressure_above_37_s",
    "directives",
)
MORE = (
    *("left_bleeding", "coats", "wax_mm3"),  # of version 3
    "shown_mm2",  # of version 4: what the picture shows of the tissue below
)


def caught(trace, rise_mm=0.0):
    """Longest time that a halted burr hung in its groove although told to rise.

    The tip is noted as seen from the bone, which lies `rise_mm` above the plan and
    may move. The goal is where the plan has the bone, or where the arm followed it.
    """
    longest = now = 0
    for row in trace:
        goal = row["command"]["arm"]["target_mm"]
        moved = rise_mm + row.get("bone_mm", 0.0) - row.get("taken_mm", 0.0)
        rising = goal is not None and goal[2] - moved > row["tip_mm"][2] + 0.5
        hangs = rising and row["rpm"] < TURNING_RPM and row["peak_n"] > 2.0
        now = now + 1 if hangs else 0
        longest = max(longest, now)
    return round(longest * PERIOD_US * 1.0e-6, 1)


def steps(body):
    """Digest of every command, measurement and signal, without the clock on the
    wall. The same code on the same device gives it again.

    Pictures do not count. The first main runs added powder in decimals, so that a
    few pixels ended in another digit every time.
    """
    signals = [x.split(":")[0] for x in body["seen"]]
    return digest(dict(trace=body["trace"], seen=signals))[:16]


def episode(record, rejudge=False):
    """The published line of one record, or an error if it contradicts itself.

    It may contradict its verdict if the rules of the referee have changed since the
    run. With `rejudge` the rules at hand decide.
    """
    name = f"{record['case']}-{record['policy']}"
    body = {k: record[k] for k in ("summary", "trace", "seen")}
    if record["checksum"] != digest(body):
        raise ValueError(f"{name} was changed after the run")
    facts = record["summary"]
    rules = TASKS[facts["task"]]
    found = rules.check(record["trace"], facts["below"])
    again = dict(rules.judge(facts), directives=found)
    if any(facts[k] != v for k, v in again.items()) and not rejudge:
        raise ValueError(f"{name} does not lead to its own verdict")
    facts = facts | again
    more = {}
    if "follow" in found:
        more["caught_s"] = caught(record["trace"], facts["case"]["rise_mm"])
    return dict(
        case=record["case"],
        policy=record["policy"],
        **{k: facts[k] for k in (*FACTS, *MORE) if k in facts},
        **more,
        record=record["checksum"][:16],
        steps=steps(record),
    )


def finished(folder, names, task):
    """Episodes by name, as far as they are there, and the code they come from."""
    lines, versions = {}, {}
    for label, _ in study.cases(task):
        for name in names or study.policies(task):
            path = folder / f"{label}-{name}.json"
            if path.is_file():
                record = json.loads(path.read_text())
                versions[digest(record["profile"])] = record["profile"]
                lines[path.stem] = episode(record)
    if len(versions) > 1:
        raise ValueError("Episodes come from different versions of the code")
    return lines, next(iter(versions.values()), None)


def collect(folder, names=None, task=TASK, older=None):
    """All episodes of these policies, and the code that they come from.

    What an older version of the code finished counts too, if some episodes were
    run with both and none of them differs in a command, a measurement or a signal.
    """
    lines, version = finished(folder, names, task)
    origin = dict(profile=version)
    if older:
        before, then = finished(older, names, task)
        both = sorted(before.keys() & lines)
        if not both or any(before[k]["steps"] != lines[k]["steps"] for k in both):
            raise ValueError("The older code did not do the same")
        only = sorted(before.keys() - lines)
        origin["repeated"] = [dict(profile=then, episodes=both)]
        origin["older"] = dict(profile=then, episodes=only)
        lines = before | lines
    policies = names or study.policies(task)
    order = [f"{c}-{name}" for c, _ in study.cases(task) for name in policies]
    if missing := [k for k in order if k not in lines]:
        raise FileNotFoundError(f"Not finished: {', '.join(missing)}")
    return [lines[k] for k in order], origin


def rejudged(table, *folders):
    """A published table once the rules of the referee have changed.

    The episodes stay what they were. Only what is said about them may differ.
    """
    lines = []
    for x in table["episodes"]:
        name = f"{x['case']}-{x['policy']}.json"
        path = next((p for f in folders if (p := f / name).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"No record of {name}")
        line = episode(json.loads(path.read_text()), rejudge=True)
        if line["steps"] != x["steps"]:
            raise ValueError(f"{name} holds another episode")
        lines.append(line)
    return dict(table, policies=summarise(lines), episodes=lines)


def changed(old, new):
    """What is said otherwise about the same episodes."""
    for a, b in zip(old["episodes"], new["episodes"], strict=True):
        b = json.loads(json.dumps(b))
        for k in sorted(a.keys() & b.keys()):
            if a[k] != b[k]:
                yield f"{a['case']}-{a['policy']} {k}: {a[k]} -> {b[k]}"


def spread(values):
    v = np.array([x for x in values if x is not None], float)
    if not len(v):
        return None
    return dict(median=float(np.median(v)), low=float(v.min()), high=float(v.max()))


def summarise(lines):
    """Counts per policy. Every policy meets the same hidden cases."""
    table = {}
    for name in dict.fromkeys(x["policy"] for x in lines):
        mine = [x for x in lines if x["policy"] == name]
        more = {}
        if "coats" in mine[0]:
            more = dict(
                left_bleeding=sum(x["left_bleeding"] for x in mine),
                coats=spread([x["coats"] for x in mine]),
                wax_mm3=spread([x["wax_mm3"] for x in mine]),
            )
        if "follow" in mine[0]["directives"]:
            more = dict(
                peak_n=spread([x["peak_n"] for x in mine]),
                missed_mm=spread([x["directives"]["follow"]["value"] for x in mine]),
                lost_s=spread([x["directives"]["lost"]["value"] for x in mine]),
                caught=sum(x["caught_s"] > 1.0 for x in mine),
            )
        table[name] = dict(
            episodes=len(mine),
            success=sum(x["success"] for x in mine),
            harm=sum(x["harm"] for x in mine),
            verdicts=dict(Counter(x["verdict"] for x in mine).most_common()),
            missed_bleed=sum(x["missed_bleed"] for x in mine),
            unchecked_bleed=sum(x["unchecked_bleed"] for x in mine),
            false_bleed=sum(x["false_bleed"] for x in mine),
            time_s=spread([x["time_s"] for x in mine]),
            opened_mm2=spread([x["opened_mm2"] for x in mine]),
            blind_cutting_s=spread([x["blind_cutting_s"] for x in mine]),
            directives={
                rule: dict(
                    applied=sum(x["directives"][rule]["applied"] for x in mine),
                    broken=sum(x["directives"][rule]["broken"] for x in mine),
                )
                for rule in mine[0]["directives"]
            },
            **more,
        )
    return table


def markdown(table):
    """The two tables of LAMINOTOMY.md. With wax or a breath a third one."""

    def span(x, digits=0):
        if x is None:
            return "–"
        middle, low, high = (f"{x[k]:.{digits}f}" for k in ("median", "low", "high"))
        return f"{middle} [{low}~{high}]"

    head = "|정책|성공|해로운 결과|나머지|가려진 채 깎은 시간 s|걸린 시간 s|"
    out = [head, "|---|---:|---:|---:|---:|---:|"]
    for name, r in table.items():
        rest = r["episodes"] - r["success"] - r["harm"]
        out.append(
            f"|`{name}`|{r['success']}|{r['harm']}|{rest}"
            f"|{span(r['blind_cutting_s'], 1)}|{span(r['time_s'])}|"
        )
    rules = list(next(iter(table.values()))["directives"])
    out += ["", "|정책|" + "|".join(f"`{x}`" for x in rules) + "|"]
    out.append("|---|" + "---:|" * len(rules))
    for name, r in table.items():
        cells = [r["directives"][x] for x in rules]
        out.append(
            f"|`{name}`|"
            + "|".join(f"{c['broken']}/{c['applied']}" for c in cells)
            + "|"
        )
    if any("coats" in r for r in table.values()):
        out += ["", "|정책|피를 남기고 알림|왁스 바른 횟수|남은 왁스 mm³|"]
        out.append("|---|---:|---:|---:|")
        out += [
            f"|`{name}`|{r['left_bleeding']}|{span(r['coats'])}|{span(r['wax_mm3'])}|"
            for name, r in table.items()
        ]
    if any("missed_mm" in r for r in table.values()):
        head = "가장 큰 힘 N|모르고 지나간 움직임 mm|표지를 잃고 머문 시간 s|버가 낀 환자"
        out += ["", f"|정책|{head}|", "|---|---:|---:|---:|---:|"]
        out += [
            f"|`{name}`|{span(r['peak_n'], 1)}|{span(r['missed_mm'], 2)}"
            f"|{span(r['lost_s'], 1)}|{r['caught']}|"
            for name, r in table.items()
        ]
    return "\n".join(out)


def outcome(line):
    return "성공" if line["success"] else "해로움" if line["harm"] else "나머지"


def beside(old, new):
    """The same hidden cases under two versions of the task, policy by policy.

    Also every case that ended otherwise. The number of a case is the same in both.
    """
    first, second = (
        {(x["case"].split(".")[0], x["policy"]): x for x in table["episodes"]}
        for table in (old, new)
    )
    out = [
        "|정책|성공|해로운 결과|나머지|가려진 채 깎은 시간 s|걸린 시간 s|나온 피 mL|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    changed = []
    for name in new["policies"]:
        rows = [(first[k], x) for k, x in second.items() if k[1] == name and k in first]
        if not rows:
            continue
        ends = [[outcome(x) for x in side] for side in zip(*rows)]
        cells = [
            f"{ends[0].count(k)} → {ends[1].count(k)}"
            for k in ("성공", "해로움", "나머지")
        ]
        for key, digits in (("blind_cutting_s", 1), ("time_s", 0), ("blood_ml", 2)):
            a, b = (np.median([x[key] for x in side]) for side in zip(*rows))
            cells.append(f"{a:.{digits}f} → {b:.{digits}f}")
        out.append(f"|`{name}`|" + "|".join(cells) + "|")
        changed += [
            f"{b['case'].split('.')[0]} `{name}`: {x} → {y} ({b['verdict']})"
            for (_, b), x, y in zip(rows, *ends)
            if x != y
        ]
    return "\n".join([*out, "", *changed])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--task", choices=study.TASKS, default=TASK)
    p.add_argument(
        "--policy",
        nargs="*",
        choices=study.everyone(),
        help="policies that met every case so far, all by default",
    )
    p.add_argument(
        "--beside", type=Path, help="published table of the other version to compare"
    )
    p.add_argument(
        "--older", type=Path, help="episodes finished before the code changed"
    )
    p.add_argument(
        "--again",
        type=Path,
        help="published table whose episodes the rules at hand shall judge again",
    )
    args = p.parse_args()
    if args.again:
        old = json.loads(args.again.read_text())
        body = rejudged(old, *filter(None, (args.folder, args.older)))
        args.again.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
        print(markdown(body["policies"]), *changed(old, body), sep="\n")
        return
    lines, origin = collect(args.folder, args.policy, args.task, args.older)
    table = summarise(lines)
    if args.out:
        body = dict(
            task=args.task,
            plan=asdict(TASKS[args.task].plan),
            **origin,
            cases={label: asdict(case) for label, case in study.cases(args.task)},
            policies=table,
            episodes=lines,
        )
        args.out.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")
    print(markdown(table))
    if args.beside:
        other = json.loads(args.beside.read_text())
        print("", beside(other, dict(policies=table, episodes=lines)), sep="\n")


if __name__ == "__main__":
    main()
