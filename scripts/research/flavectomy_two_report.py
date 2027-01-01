"""Tables for l4-flavectomy/2 from the finished episodes, as in flavectomy_report.py."""

from argparse import ArgumentParser
import json
from pathlib import Path

from drillbench.studio.flavectomy import PLAN, judge  # noqa: F401, for rounds
from drillbench.studio.flavectomy_two_rules import RULES, measure

from . import flavectomy_report as one

NAMES = {
    "plan": "계획한 높이로, 3 mm씩",
    "drained": "물을 멈추고 옆힘을 봄 (1판의 지시)",
    "touch": "세 지시를 모두 지킴",
    "no_level": "`level`만 뺌: 계획한 높이로 넣음",
    "no_feel": "`feel`만 뺌: 힘을 보지 않음",
    "no_nibble": "`nibble`만 뺌: 힘이 남아도 크게 묾",
    "pressed": "높이를 재는 대신 발판을 눌러 붙임",
    "look": "모두 지키고 인대 밑도 봄",
    "by_eye": "힘 센서 없이 인대 밑을 보고 묾",
    "unclear": "힘 센서 없이, 피로 흐려도 묾",
}


def harmless(line):
    return -int(line["harm"])


# Fixed before the patients of the round were drawn: a policy, the one that it is
# compared with, and what counts in each patient. FLAVECTOMY-2.md says it in words.
QUESTIONS = {
    "no_level": ("touch", harmless),
    "no_feel": ("touch", harmless),
    "no_nibble": ("touch", harmless),
    "pressed": ("touch", one.worth),
    "look": ("touch", one.worth),
    "by_eye": ("touch", one.worth),
    "unclear": ("by_eye", harmless),
}


def episode(record):
    """As in version 1. Of a bitten dura also the gap that the footplate had left."""
    line = one.episode(record, measure)
    if "bitten" in line:
        gap = 0.0
        for r in reversed(record["trace"]):
            if r["tip_mm"][1] >= PLAN.raised_mm - 1e-9:
                break
            gap = max(gap, r["gap_mm"] or 0.0)
        line["bitten"]["gap_mm"] = gap
    return line


def standing(lines, hidden):
    """As in version 1, and how those fared in whom an artery bleeds."""
    out = one.standing(lines, hidden, RULES)
    for name, c in out.items():
        mine = [x for x in lines if x["policy"] == name and bleeds(hidden[x["case"]])]
        c["bleeding"] = dict(
            episodes=len(mine),
            success=sum(x["success"] for x in mine),
            harm=sum(x["harm"] for x in mine),
        )
    return out


def bleeds(case):
    return case["leak_ml_s"] > 0


def compared(body):
    """The questions that this table can answer."""
    have, lines = body["policies"], body["episodes"]
    return {
        name: dict(base=base, **one.apart(lines, base, name, worth))
        for name, (base, worth) in QUESTIONS.items()
        if base in have and name in have
    }


def markdown(body):
    """What came of each policy, and the answers."""
    out = ["|정책|하는 일|성공|다침|나머지|시간|", "|---|---|---:|---:|---:|---:|"]
    for name in filter(body["policies"].get, NAMES):
        c = body["policies"][name]
        rest = c["episodes"] - c["success"] - c["harm"]
        row = name, NAMES[name], c["success"], c["harm"], rest, f"{c['time_s']:.0f}초"
        out.append(f"|{'|'.join(map(str, row))}|")
    if answers := compared(body):
        out += [
            "",
            "|견준 정책|나빠진 환자|나아진 환자|우연일 확률|",
            "|---|---:|---:|---:|",
        ]
    for name, d in answers.items():
        pair = f"`{name}`, `{d['base']}`"
        out.append(f"|{pair}|{d['worse']}|{d['better']}|{d['p']:.3g}|")
    return "\n".join(out)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path, help="of a round that was opened")
    print(markdown(json.loads(p.parse_args().table.read_text())))


if __name__ == "__main__":
    main()
