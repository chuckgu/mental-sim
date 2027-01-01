"""Render public references only. No workspace database or participant files are read."""

from drillbench.studio.competition import leaderboard, protocol
from drillbench.studio.references import references


def markdown():
    out = [
        "# Public baseline leaderboard",
        "",
        "Known CT fixtures · 105 actions per trial · synthetic L4 research task. Scores are percentages of all scheduled trials. Every reference is a simulated controller. No external entrants or patient measurements are included.",
        "",
        "두 변동 평가의 CT와 동작 조건은 같다. 정밀 평가는 2 ms마다 계산한 공구의 기준면 통과와 골 간섭도 검사한다. 각 평가에서 같은 CT를 반복하며, 반복을 독립 환자 표본으로 해석할 수 없다.",
        "",
        "[Reproduce and submit](../docs/product/research/WORKFLOWS.md) · [Numerical validation](../docs/product/research/NUMERICS.md) · [Local interactive leaderboard](http://127.0.0.1:8780/spine#leaderboard)",
        "",
        "[Download the offline precision report](precision.html) to inspect individual trials in a local browser. [Run an evaluation event](../docs/product/research/RANKING.md) with your own submissions.",
    ]
    for key in ("precision", "stress", "quick"):
        p = protocol(key)
        ranked = leaderboard(references(key), key)
        out.extend(
            [
                "",
                f"## {key.title()} · {p['score_rule']}",
                "",
                f"{len(p['trials'])} trials on CT {', '.join(p['assets'])} · 0/100 ms lag · [replay records](../assets/studio/references/{key}.json)",
                "",
                "| Rank | Controller | Score | Success | Adverse | Crossings | Idle | Errors | Mean coverage |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in ranked:
            crossings = (
                r["plane_crossings"] if r["plane_crossings"] is not None else "—"
            )
            out.append(
                f"| {r['rank']} | `{r['agent']}` | {r['score']:.2f} | {r['success']}/{r['total']} | {r['adverse']} | {crossings} | {r['abandoned']} | {r['errors']} | {r['mean_coverage']:.2f}% |"
            )
        out.extend(["", f"Protocol fingerprint `{p['fingerprint']}`"])
    out.extend(
        [
            "",
            "## Interpretation",
            "",
            "All tracks require the bone goal, retraction, no blocked requests, no torque saturation and no drill contact with the simulated ligament. Adverse counts trials with out-of-bounds removal, protected load or drill contact. Precision additionally counts plane crossings and guarded bone overlaps as adverse. A dash indicates the crossing criterion was not evaluated for that track. Zero removal is counted as idle.",
            "",
            "The score cannot establish clinical safety, generalization or compliance with an observation-only policy. To regenerate after a full setup run `.studio-env/bin/python -m scripts.research.standings > benchmarks/README.md`. Run `./studio verify` separately to recompute every reference.",
        ]
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(markdown(), end="")
