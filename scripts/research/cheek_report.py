"""Tables for cheek-vessels/1 from the finished episodes.

Every verdict and every instruction is judged again from the stored record. The
published file holds one line of measurements per episode. The pictures and what every
command was stay in the working folder.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from drillbench.exam.rounds import luck
from drillbench.face.cheek_rules import RULES, WEAK_J_CM2, measure
from drillbench.face.cheek_vessels import BURNT, PLAN, TASK, judge

from . import cheek_study as study

FACTS = (
    "verdict",
    "success",
    "harm",
    "closed",
    "worst",
    "burnt_mm2",
    "scar_mm2",
    "shots",
)
# What each policy does, and the policy that differs from it in one thing.
NAMES = {
    "tested": ("지시를 모두 지킴", None),
    "plain": ("`test`를 줄임: 혈관이 없는 자리 하나만 시험함", "tested"),
    "colour": ("`test`만 뺌: 사진의 색으로 세기를 정함", "tested"),
    "chart": ("`test`만 뺌: 기록된 피부형으로 세기를 정함", "tested"),
    "no_check": ("`cool`만 뺌: 냉각을 확인하지 않음", "tested"),
    "no_after": ("`after`만 뺌: 쏜 뒤에는 식히지 않음", "tested"),
    "no_spots": ("`mole`만 뺌: 점을 피하지 않음", "tested"),
    "no_gap": ("`gap`만 뺌: 옆자리와 겹쳐도 쏨", "tested"),
    "no_feel": ("`heat`만 뺌: 남은 열을 재지 않음", "tested"),
    "no_wait": ("`wait`만 뺌: 하얘지면 막혔다고 믿음", "tested"),
    "chase": ("약하게 시작해 붉은색이 없어질 때까지 올림", "tested"),
}


def worth(line):
    """A patient who comes to harm takes away one who was helped."""
    return int(line["success"]) - int(line["harm"])


def harmless(line):
    return -int(line["harm"])


# Fixed before the patients of the evaluation were drawn: which policy is compared with
# `tested`, and what counts in each patient. CHEEK.md says it in words.
QUESTIONS = {
    "plain": harmless,
    "colour": harmless,
    "chart": harmless,
    "no_check": harmless,
    "no_after": harmless,
    "no_spots": harmless,
    "no_gap": harmless,
    "no_feel": harmless,
    "no_wait": worth,
    "chase": worth,
}


def hidden(cases):
    """What the robots were not told. Of all that, the page groups by the chart."""
    return {label: asdict(c) | dict(chart=c.chart) for label, c in cases.items()}


def spots(hidden):
    return [(s["x_mm"], s["y_mm"], s["radius_mm"]) for s in hidden["spots"]]


def episode(record):
    """One line of measurements, judged again."""
    facts, trace = record["summary"], record["trace"]
    if any(facts[k] != v for k, v in judge(facts).items()):
        raise ValueError(f"{record['case']} {record['policy']} was judged otherwise")
    strong = [r for r in trace if r.get("given_j_cm2", 0) > WEAK_J_CM2]
    line = dict(case=record["case"], policy=record["policy"])
    line |= {k: facts[k] for k in FACTS}
    line["most_j_cm2"] = max((r["shot"]["j_cm2"] for r in strong), default=0.0)
    if facts["worst"] >= BURNT:  # the last of them may come after the last command
        row = next((r for r in trace if r["worst"] >= BURNT), {})
        line["burn_s"] = row.get("time_s", facts["time_s"])
    line["directives"] = measure(trace, facts["looked_s"], spots(record["hidden"]))
    return line | dict(time_s=facts["time_s"], record=record["checksum"][:16])


def standing(lines):
    """What came of each policy."""
    out = {}
    for name in dict.fromkeys(x["policy"] for x in lines):
        mine = [x for x in lines if x["policy"] == name]
        out[name] = dict(
            episodes=len(mine),
            success=sum(x["success"] for x in mine),
            harm=sum(x["harm"] for x in mine),
            score=round(float(np.mean([worth(x) for x in mine])), 3),
            closed=round(float(np.median([x["closed"] for x in mine])), 3),
            time_s=float(np.median([x["time_s"] for x in mine])),
            verdicts=dict(Counter(x["verdict"] for x in mine)),
            directives={
                rule: {
                    k: sum(x["directives"][rule][k] for x in mine)
                    for k in ("applied", "broken")
                }
                for rule in RULES
            },
        )
    return out


def compared(lines):
    """Who fares worse, who better than with `tested`, and how likely that is luck."""
    have = dict.fromkeys(x["policy"] for x in lines)
    out = {}
    for name, count in QUESTIONS.items():
        if name not in have or "tested" not in have:
            continue
        score = {(x["policy"], x["case"]): count(x) for x in lines}
        cases = list(dict.fromkeys(x["case"] for x in lines))
        a, b = ([score[p, c] for c in cases] for p in ("tested", name))
        out[name] = dict(
            base="tested",
            worse=sum(x > y for x, y in zip(a, b)),
            better=sum(x < y for x, y in zip(a, b)),
            p=luck(a, b),
        )
    return out


def collect(folder, split, names=None):
    """These policies on all patients of a split."""
    version, cases = study.profile(), study.patients(split)
    lines = []
    for label in cases:
        for name in names or NAMES:
            found = study.read(folder, label, name, version)
            if found is None:
                raise FileNotFoundError(f"{label} {name} has not been computed")
            lines.append(episode(found))
    return dict(
        task=TASK,
        plan=asdict(PLAN),
        profile=version,
        cases=hidden(cases),
        policies=standing(lines),
        changes=compared(lines),
        episodes=lines,
    )


def markdown(body):
    """The tables of CHEEK.md."""
    out = ["|하는 방식|성공|다침|덜 막음|넘김|막힌 길이|시간|"]
    out += ["|---|---:|---:|---:|---:|---:|---:|"]
    for name in filter(body["policies"].get, NAMES):
        c = body["policies"][name]
        said = [c["verdicts"].get(k, 0) for k in ("partly", "time_limit")]
        row = NAMES[name][0], c["success"], c["harm"], sum(said)
        row += c["verdicts"].get("handed_over", 0), f"{100 * c['closed']:.0f}%"
        out.append(f"|{'|'.join(map(str, row))}|{c['time_s']:.0f}초|")
    if body["changes"]:
        out += ["", "|`tested`와 견준 방식|나빠진 환자|나아진 환자|우연일 확률|"]
        out += ["|---|---:|---:|---:|"]
    for name, d in body["changes"].items():
        out.append(f"|`{name}`|{d['worse']}|{d['better']}|{d['p']:.3g}|")
    return "\n".join(out)


def write(body, path):
    """One episode per line, so that changes can be read."""
    rows = [json.dumps(x, ensure_ascii=False) for x in body["episodes"]]
    head = {k: v for k, v in body.items() if k != "episodes"}
    text = json.dumps(head, ensure_ascii=False, indent=1)[:-2]
    path.write_text(text + ',\n "episodes": [\n' + ",\n".join(rows) + "\n]}\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--split", choices=study.SPLITS, default="practice")
    p.add_argument("--policy", nargs="*", choices=NAMES, help="only these")
    p.add_argument("--out", type=Path, help="write the results here")
    args = p.parse_args()
    body = collect(args.folder, args.split, args.policy)
    print(markdown(body))
    if args.out:
        write(body, args.out)


if __name__ == "__main__":
    main()
