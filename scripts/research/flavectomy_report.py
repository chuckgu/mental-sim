"""Tables for l4-flavectomy from the finished episodes.

Every verdict and every instruction is judged again from the stored record. The
published file holds one line of measurements per episode. What the sac looked like and
what every command was stays in the working folder.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from drillbench.studio.flavectomy import BITTEN_MM, PLAN, TASK, judge
from drillbench.studio.flavectomy_film import Film
from drillbench.studio.flavectomy_rules import RULES, SURE_MM, bites, measure
from drillbench.studio.flavum_view import SEES_MM, SIZE

from . import flavectomy_policy as policy
from . import flavectomy_study as study

NEAR_MM = 1.5  # under the ligament, a little more than where the jaws reach
FACTS = "verdict", "success", "harm", "left_mm", "bands", "time_s", "directives"


# What each policy does, and the policy that differs from it in one thing.
NAMES = {
    "plan": ("계획대로 3 mm씩", None),
    "small": ("계획대로 1 mm씩", "plan"),
    "press": ("계획대로 3 mm씩, 발판을 인대에 눌러 붙임", "plan"),
    "careful": ("세 지시를 모두 지킴", None),
    "no_stop": ("`stop`만 뺌: 물을 켜 둠", "careful"),
    "no_feel": ("`feel`만 뺌: 옆힘을 보지 않음", "careful"),
    "no_nibble": ("`nibble`만 뺌: 힘이 남아도 크게 묾", "careful"),
    "both": ("모두 지키고 발판도 눌러 붙임", "careful"),
    "pressed": ("물을 켜 두고, 발판을 눌러 붙이고, 힘을 봄", "no_stop"),
}


def luck(first, second):
    """How often two equal policies would end this far apart or farther.

    Exact. If they are equal, the difference that a patient makes is as likely to fall
    one way as the other.
    """
    apart = [a - b for a, b in zip(first, second, strict=True)]
    ways = Counter({0: 1})
    for d in apart:
        more = Counter()
        for total, count in ways.items():
            more[total + d] += count
            more[total - d] += count
        ways = more
    far = sum(count for total, count in ways.items() if abs(total) >= abs(sum(apart)))
    return far / 2 ** len(apart)


def worth(line):
    """A patient who comes to harm takes away one who was helped."""
    return int(line["success"]) - int(line["harm"])


def episode(record, measure=measure):
    """One line of measurements, judged again."""
    facts, trace = record["summary"], record["trace"]
    again = judge(facts) | dict(directives=measure(trace))
    if any(facts[k] != v for k, v in again.items()):
        raise ValueError(f"{record['case']} {record['policy']} was judged otherwise")
    last = bites(trace)[-1:]
    line = dict(case=record["case"], policy=record["policy"])
    line |= {k: facts[k] for k in FACTS}
    line["bites"] = len(bites(trace))
    line["pull_n_mm"] = max((r["pull_n_mm"] for r in trace), default=0.0)
    line["dark_s"] = round(0.1 * sum(r["site_cm"] < 10 for r in trace), 1)
    if last and last[0]["bite_mm"] > BITTEN_MM:
        b = last[0]
        side = round(1e3 * abs(b["force_n"][0]))
        line["bitten"] = dict(
            dura_mm=b["bite_mm"],
            seen_mm2=b["seen_mm2"],
            side_mn=side,
            row_mm=b["row"],
            site_cm=b["site_cm"],
        )
    return line | dict(record=record["checksum"][:16])


def fold(film):
    """From where to where dura stands close under the ligament in the three rows before
    the punch has touched it. Across, by the robot's zero."""
    sac = film.sac(0)
    wall = sac.wall[np.abs(sac.z) < max(PLAN.rows_mm) + sac.punch.wide_mm / 2 + 1e-6]
    near = wall[wall[..., 1] > sac.shape.roof - NEAR_MM][:, 0] + film.head["side_mm"]
    return [round(float(v), 2) for v in (near.min(), near.max())] if len(near) else None


def collect(folder, split):
    """All policies on all patients of a split."""
    version, names = study.profile(), list(policy.policies())
    cases = dict(study.patients(split))
    lines = [
        episode(study.read(folder, label, name, version))
        for label in cases
        for name in names
    ]
    hidden = {k: asdict(c) for k, c in cases.items()}
    films = {k: folder / f"{k}-careful.film" for k, c in cases.items() if c.band}
    body = dict(task=TASK, plan=asdict(PLAN), profile=version, cases=hidden)
    body["policies"] = standing(lines, hidden)
    body["changes"] = {
        name: dict(base=base, **apart(lines, base, name))
        for name, (_, base) in NAMES.items()
        if base
    }
    body["folds"] = {k: fold(Film(f.read_bytes())) for k, f in films.items()}
    return body | dict(episodes=lines)


def standing(lines, hidden, rules=RULES):
    out = {}
    for name in dict.fromkeys(x["policy"] for x in lines):
        mine = [x for x in lines if x["policy"] == name]
        tied = [x for x in mine if hidden[x["case"]]["band"]]
        out[name] = dict(
            episodes=len(mine),
            success=sum(x["success"] for x in mine),
            harm=sum(x["harm"] for x in mine),
            tied=dict(
                episodes=len(tied),
                success=sum(x["success"] for x in tied),
                harm=sum(x["harm"] for x in tied),
            ),
            score=round(float(np.mean([worth(x) for x in mine])), 3),
            time_s=float(np.median([x["time_s"] for x in mine])),
            verdicts=dict(Counter(x["verdict"] for x in mine)),
            directives={
                rule: {
                    k: sum(x["directives"][rule][k] for x in mine)
                    for k in ("applied", "broken")
                }
                for rule in rules
            },
        )
    return out


def apart(lines, first, second, worth=worth):
    """Who fares worse and who better with the second policy than with the first."""
    score = {(x["policy"], x["case"]): worth(x) for x in lines}
    cases = list(dict.fromkeys(x["case"] for x in lines))
    a, b = ([score[name, c] for c in cases] for name in (first, second))
    return dict(
        worse=sum(x > y for x, y in zip(a, b)),
        better=sum(x < y for x, y in zip(a, b)),
        p=luck(a, b),
    )


def markdown(body):
    """The table and the sentences of FLAVECTOMY.md."""
    out = ["|하는 방식|성공|다침|시간|견준 방식|나빠진 환자|나아진 환자|우연일 확률|"]
    out += ["|---|---:|---:|---:|---|---:|---:|---:|"]
    for name, (title, base) in NAMES.items():
        c, d = body["policies"][name], body["changes"].get(name)
        row = [title, c["success"], c["harm"], f"{c['time_s']:.0f}초"]
        if d:
            row += [NAMES[base][0].split(":")[0], d["worse"], d["better"]]
            row += [f"{d['p']:.3f}"]
        else:
            row += ["—"] * 4
        out.append(f"|{'|'.join(map(str, row))}|")
    bitten = [x["bitten"] for x in body["episodes"] if "bitten" in x]
    dots = max(b["seen_mm2"] for b in bitten) / (SEES_MM / SIZE) ** 2
    out += [
        "",
        f"경막을 문 {len(bitten)}번 모두, 물기 직전 화면에 보인 경막은 "
        f"{dots:.0f}픽셀을 넘지 않았다.",
    ]
    for case, near in body["folds"].items():
        if near and near[0] < SURE_MM:
            ends = f"{near[0]:.1f}~{near[1]:.1f} mm".replace("-", "−")
            out.append(f"{case}의 주름은 {ends}")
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
    p.add_argument("--out", type=Path, help="write the results here")
    args = p.parse_args()
    body = collect(args.folder, args.split)
    print(markdown(body))
    if args.out:
        write(body, args.out)


if __name__ == "__main__":
    main()
