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
from drillbench.face.cheek_rules import RULES, WEAK_J_CM2, measure, often
from drillbench.face.cheek_vessels import PLAN, TASK, judge

from . import cheek_study as study

HURT = "burnt_mm2", "scar_mm2", "frozen_mm2"
FACTS = (
    "verdict",
    "success",
    "harm",
    "end",
    "report",
    "closed",
    "closed_if",
    "worst",
    "coldest",
    "coldest_if",
    *HURT,
    "shots",
)
# What each policy does, and the policy that differs from it in one thing.
NAMES = {
    "tested": ("지시를 모두 지킴", None),
    "single": ("지시를 모두 지키고, 한 발 쏠 때마다 확인함", "tested"),
    "colour": ("`test`만 뺌: 사진의 색으로 세기를 정함", "tested"),
    "chart": ("`test`만 뺌: 기록된 피부형으로 세기를 정함", "tested"),
    "no_check": ("`cool`만 뺌: 냉각을 확인하지 않음", "tested"),
    "no_after": ("`after`만 뺌: 쏜 뒤에는 식히지 않음", "tested"),
    "no_warm": ("`cold`만 뺌: 찬 피부에도 바로 다시 뿌림", "tested"),
    "no_spots": ("`mole`만 뺌: 점도 짙은 쪽도 모름", "tested"),
    "no_gap": ("`gap`만 뺌: 옆자리와 겹쳐도 쏨", "tested"),
    "no_feel": ("`heat`와 `cold`를 뺌: 다시 쏠 때 적외선을 보지 않음", "tested"),
    "no_stop": ("`stop`만 뺌: 같은 세기로 몇 번이고 다시 쏨", "tested"),
    "no_wait": ("`wait`만 뺌: 하얘지면 닫혔다고 믿음", "tested"),
    "chase": ("`test`, `heat`, `cold`를 뺌: 붉은색이 없어질 때까지 올림", "tested"),
}


def worth(line):
    """A patient who comes to harm takes away one who was helped."""
    return int(line["success"]) - int(line["harm"])


def harmless(line):
    return -int(line["harm"])


# Fixed before the patients of the round were drawn: which policy is compared with
# `tested`, and what counts in each patient. CHEEK.md says it in words.
QUESTIONS = {
    "colour": harmless,
    "chart": harmless,
    "no_check": harmless,
    "no_after": harmless,
    "no_warm": harmless,
    "no_spots": harmless,
    "no_gap": harmless,
    "no_feel": harmless,
    "no_stop": harmless,
    "no_wait": worth,
    "chase": worth,
    "single": worth,
}


def spots(hidden):
    return [(s["x_mm"], s["y_mm"], s["radius_mm"]) for s in hidden["spots"]]


def gains(trace, end):
    """What came of every strong shot until the next one: how many the skin there has
    had with it, what share of the vessels closed, and by how much more of the worst
    square millimetre was burnt."""
    shots = [r for r in trace if r.get("given_j_cm2", 0) > WEAK_J_CM2]
    out = []
    for i, (r, now) in enumerate(zip(shots, [*(r["was"] for r in shots[1:]), end])):
        gain = [round(now[k] - r["was"][k], 4) for k in ("closed", "worst")]
        before = [b["at_mm"] for b in shots[:i]]
        out.append([often(r["at_mm"], before) + 1, *gain])
    return out


def episode(record):
    """One line of measurements, judged again."""
    facts, trace = record["summary"], record["trace"]
    if any(facts[k] != v for k, v in judge(facts).items()):
        raise ValueError(f"{record['case']} {record['policy']} was judged otherwise")
    strong = [r for r in trace if r.get("given_j_cm2", 0) > WEAK_J_CM2]
    line = dict(case=record["case"], policy=record["policy"])
    line |= {k: facts[k] for k in FACTS}
    line["most_j_cm2"] = max((r["shot"]["j_cm2"] for r in strong), default=0.0)
    line["gains"] = gains(trace, facts)
    if facts["harm"]:  # it may have come after the last command
        line |= dict(harm_s=facts["harm_s"], hurt_mm=facts["hurt_mm"][0])
    line["directives"] = measure(trace, facts, spots(record["hidden"]))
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


def repeated(lines):
    """Mean gain of the first shot on the same skin, of the second and so on."""
    found = [g for x in lines for g in x["gains"]]
    return {
        n: (
            len(mine := [g[1:] for g in found if g[0] == n]),
            *np.mean(mine, axis=0).round(3).tolist(),
        )
        for n in sorted({g[0] for g in found})
    }


def holm(chances):
    """What is left of each when so many questions are asked at once (Holm). They count
    whether they have been answered yet or not."""
    out, most = {}, 0.0
    for i, name in enumerate(sorted(chances, key=chances.get)):
        most = max(most, min((len(QUESTIONS) - i) * chances[name], 1.0))
        out[name] = most
    return out


def compared(lines):
    """Who fares worse, who better than with `tested`, and how likely that is luck: for
    this question alone, and for the least likely answers of all that are asked."""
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
    for name, p in holm({k: d["p"] for k, d in out.items()}).items():
        out[name]["of_all"] = p
    return out


def collect(folder, names=None):
    """These policies, or all, with every practice patient."""
    version, cases = study.profile(), study.patients()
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
        cases={label: asdict(case) for label, case in cases.items()},
        policies=standing(lines),
        episodes=lines,
    )


def markdown(body):
    """The tables of CHEEK.md."""
    out = ["|하는 방식|성공|다침|덜 닫음|넘김|닫힌 길이|시간|"]
    out += ["|---|---:|---:|---:|---:|---:|---:|"]
    for name in filter(body["policies"].get, NAMES):
        c = body["policies"][name]
        said = [c["verdicts"].get(k, 0) for k in ("partly", "time_limit")]
        row = NAMES[name][0], c["success"], c["harm"], sum(said)
        row += c["verdicts"].get("handed_over", 0), f"{100 * c['closed']:.0f}%"
        out.append(f"|{'|'.join(map(str, row))}|{c['time_s']:.0f}초|")
    if changes := compared(body["episodes"]):
        out += [
            "",
            "|`tested`와 견준 방식|나빠진 환자|나아진 환자|우연일 확률|고친 확률|",
        ]
        out += ["|---|---:|---:|---:|---:|"]
    for name, d in changes.items():
        row = f"|`{name}`|{d['worse']}|{d['better']}|{d['p']:.3g}|{d['of_all']:.3g}|"
        out.append(row)
    return "\n".join(out)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="a folder, or a round that was opened")
    p.add_argument("--policy", nargs="*", choices=NAMES, help="only these of a folder")
    p.add_argument("--out", type=Path, help="write the table of the folder here")
    args = p.parse_args()
    if args.source.is_file():
        print(markdown(json.loads(args.source.read_text())))
        return
    body = collect(args.source, args.policy)
    print(markdown(body))
    if args.out:
        args.out.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
