# Public baseline leaderboard

Known CT fixtures · 105 actions per trial · synthetic L4 research task. Scores are percentages of all scheduled trials. Every reference is a simulated controller. No external entrants or patient measurements are included.

두 변동 평가의 CT와 동작 조건은 같다. 정밀 평가는 2 ms마다 계산한 공구의 기준면 통과와 골 간섭도 검사한다. 각 평가에서 같은 CT를 반복하며, 반복을 독립 환자 표본으로 해석할 수 없다.

[Reproduce and submit](../docs/product/research/WORKFLOWS.md) · [Numerical validation](../docs/product/research/NUMERICS.md) · [Local interactive leaderboard](http://127.0.0.1:8780/spine#leaderboard)

[Download the offline precision report](precision.html) to inspect individual trials in a local browser. [Run an evaluation event](../docs/product/research/RANKING.md) with your own submissions.

## Precision · measured-clearance/1

24 trials on CT 113, 254, 111, 122 · 0/100 ms lag · [replay records](../assets/studio/references/precision.json)

| Rank | Controller | Score | Success | Adverse | Crossings | Idle | Errors | Mean coverage |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `rig_envelope` | 58.33 | 14/24 | 0 | 0 | 0 | 0 | 92.43% |
| 2 | `rig_bound` | 8.33 | 2/24 | 0 | 0 | 0 | 0 | 48.49% |
| 3 | `rig_goal` | 8.33 | 2/24 | 16 | 16 | 0 | 0 | 97.87% |
| 4 | `rig_intact` | 0.00 | 0/24 | 0 | 0 | 24 | 0 | 0.00% |
| 5 | `rig_guard` | 0.00 | 0/24 | 10 | 10 | 0 | 0 | 54.35% |
| 6 | `rig_access` | 0.00 | 0/24 | 24 | 24 | 0 | 0 | 100.00% |

Protocol fingerprint `3742158f3a5d97dd1e66a10f1800fb3845ddd4452f64f5ed983b974717d0dcec`

## Stress · clean-goal/1

24 trials on CT 113, 254, 111, 122 · 0/100 ms lag · [replay records](../assets/studio/references/stress.json)

| Rank | Controller | Score | Success | Adverse | Crossings | Idle | Errors | Mean coverage |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `rig_goal` | 41.67 | 10/24 | 8 | — | 0 | 0 | 97.87% |
| 2 | `rig_bound` | 8.33 | 2/24 | 0 | — | 0 | 0 | 48.49% |
| 3 | `rig_intact` | 0.00 | 0/24 | 0 | — | 24 | 0 | 0.00% |
| 4 | `rig_guard` | 0.00 | 0/24 | 10 | — | 0 | 0 | 54.35% |
| 5 | `rig_access` | 0.00 | 0/24 | 24 | — | 0 | 0 | 100.00% |

Protocol fingerprint `2662192fa823b38377cbeaf635a667f04dde193c7144c7098b8dedce06df3870`

## Quick · clean-goal/1

4 trials on CT 005, 034 · 0/100 ms lag · [replay records](../assets/studio/references/quick.json)

| Rank | Controller | Score | Success | Adverse | Crossings | Idle | Errors | Mean coverage |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `rig_goal` | 100.00 | 4/4 | 0 | — | 0 | 0 | 100.00% |
| 2 | `rig_bound` | 50.00 | 2/4 | 0 | — | 0 | 0 | 92.57% |
| 3 | `rig_intact` | 0.00 | 0/4 | 0 | — | 4 | 0 | 0.00% |
| 4 | `rig_guard` | 0.00 | 0/4 | 4 | — | 0 | 0 | 100.00% |
| 4 | `rig_access` | 0.00 | 0/4 | 4 | — | 0 | 0 | 100.00% |

Protocol fingerprint `ee1c614f3afec3fa63509849ee7777ad1c5e28a7a00fd4cc46aa24a53b25840e`

## Interpretation

All tracks require the bone goal, retraction, no blocked requests, no torque saturation and no drill contact with the simulated ligament. Adverse counts trials with out-of-bounds removal, protected load or drill contact. Precision additionally counts plane crossings and guarded bone overlaps as adverse. A dash indicates the crossing criterion was not evaluated for that track. Zero removal is counted as idle.

The score cannot establish clinical safety, generalization or compliance with an observation-only policy. To regenerate after a full setup run `.studio-env/bin/python -m scripts.research.standings > benchmarks/README.md`. Run `./studio verify` separately to recompute every reference.
