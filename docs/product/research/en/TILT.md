# Cutting a moving lamina with an uncertain CT estimate

[한국어](../TILT.md) · [Practice on CT shapes](DRY.md#when-does-a-ct-shaped-opening-look-large-enough) · [Safety instructions](INSTRUCTIONS.md) · [Task versions](LAMINOTOMY.md#versions)

**Follow the estimated slope of the inner face. Start thin layers 0.63 mm earlier if the CT reading may be off.** In this simulation that reduced reaches to dura height from 33/528 to 1/528. On a softer support it still left 3/416. If only the thinner end is known, withdraw the burr after each thin pass and look from the opposite end. That gave 0/264 reaches, compared with 83/264 from above the thinner end.

## What counts as a reach?

We fitted two planes to each of 66 lamina sites from 11 public CT scans. The 3.3 mm burr starts normal to the outer plane and travels along a 6.3 mm groove. The inner face slopes by up to 27° along that groove. One end can open while most of the burr is still cutting bone.

We tracked the deepest point of the turning burr **until the policy first recognized an opening**. We count a reach when that point crosses 0.6 mm beyond the inner face, measured along its normal. The arm and bone move with the version 4 mechanics, including breathing. There is no simulated injury, blood or fluid flow in these trials. The counts describe a geometric limit in a simulator.

## When the CT reading is wrong

We offset the slope along the groove by ±5° and central thickness by ±0.5 mm. Each site had both starting phases of a 1.5 mm breath. The policy follows the slope it was given.

* `tilted` switches to 0.30 mm passes when it expects 0.75 mm of bone to remain.
* `wary` switches 0.63 mm earlier. The extra margin covers 0.5 mm plus the rise over half the 3 mm stroke at 5°. After widening, it adds 0.30 mm passes if the opening is still below 8 mm². This study gives the policy that last yes/no answer.

Each cell gives **reaches / trials**. Peak is the largest excursion in the new L3 and L5 sites. Minimum opening and median time include all levels.

|Angle error|Thickness error|Policy|L4, 22 sites|L3 and L5, 44 sites|Peak mm|Min mm²|Median s|
|---:|---:|---|---:|---:|---:|---:|---:|
|−5°|−0.5 mm|`tilted`|1/44|2/88|0.65|6.3|47|
|−5°|−0.5 mm|`wary`|0/44|0/88|0.47|8.0|52|
|−5°|+0.5 mm|`tilted`|3/44|4/88|0.63|11.1|44|
|−5°|+0.5 mm|`wary`|0/44|0/88|0.52|8.9|46|
|+5°|−0.5 mm|`tilted`|0/44|0/88|0.50|6.9|51|
|+5°|−0.5 mm|`wary`|0/44|0/88|0.46|8.4|54|
|+5°|+0.5 mm|`tilted`|4/44|19/88|0.87|10.9|44|
|+5°|+0.5 mm|`wary`|0/44|1/88|0.64|8.0|46|

Overestimating thickness accounted for 30 of the 33 reaches with `tilted`. Eleven of its openings fell short of 8 mm². All `wary` openings met the target. Median time rose from 45 to 49 seconds.

**Why did `wary` miss one?** That L5 site sloped 20° along the groove and 27° across it. With 5.3 mm² already open, the force fell by just 9%. The robot cut another layer and reached 0.64 mm. A large opening can still escape a force check.

## When only the thinner end is known

The robot cuts level layers. The first hole is next to the end wall at the thin end. Looking down from that end lets the wall hide the opening. Looking across the groove from the other end exposes it.

![Two sight lines to the same opening. The near wall blocks the view from the head end.](../images/tilt.svg)

The two lens positions are 24 mm from the groove, 31° off the burr axis. We assume perfectly clear fluid. Only bone, burr and shaft block the view. `peek` lifts before the first thin layer and after each 0.30 mm pass. It needs 0.1 mm² in view. `watch` also checks while cutting and can fall back on a force drop. We tested `watch` on L4 only. Force-triggered inspections with `level` or `tilted` assume the policy can detect a 0.2 mm² opening once the burr is out.

|Absolute slope along groove|Method|L4 development, 14 sites|Other 52 sites|Peak on other sites, mm|Median s|
|---|---|---:|---:|---:|---:|
|≥12°|Level, wait for force drop|3/16|32/92|1.01|43|
|≥12°|Watch while cutting|2/16|1/16|0.91|45|
|≥12°|Lift and look from opposite end|0/16|0/92|0.35|54|
|≥12°|Lift and look from thin end|10/16|65/92|2.15|61|
|≥12°|Follow exact slope, wait for force drop|0/16|0/92|0.48|47|
|<12°|Level, wait for force drop|0/40|1/116|0.62|41|
|<12°|Watch while cutting|0/40|0/16|0.55|42|
|<12°|Lift and look from opposite end|0/40|0/116|0.27|49|
|<12°|Lift and look from thin end|4/40|4/116|0.66|54|
|<12°|Follow exact slope, wait for force drop|0/40|0/116|0.54|42|

One look from the thin end at L3 hit the model’s workspace limit. Its 2.15 mm excursion counts as a reach. It has no completion time and is excluded from the median. Peak refers to the deepest excursion up to recognition or termination.

Watching during a pass left the burr in the way. Withdrawing to look cost about 10 seconds compared with waiting for force to fall. Lens placement depended on the site. Of 27 steep sites, 20 were thinner toward the head. The other seven were all L5 and thinner toward the tail. At those seven sites the head view gave 0/28 reaches and the tail view 5/28.

## When the bone can move under load

The trials above used 9.27 N/mm support. At 5 N/mm the bone can rebound farther when resistance drops. In the [14 development sites](../../../../benchmarks/laminotomy-gentle.json), each method faced the same CT errors and starting phases. The time limit was 120 s. Peak includes attempts that ran out of time. The median uses finished attempts.

|Layer mm|Feed mm/s|Inspect on|Reaches|Peak mm|Timed out|Median s|
|---:|---:|---|---:|---:|---:|---:|
|0.30|2|Force drop|0/112|0.57|0/112|51|
|0.30|1|Force drop|4/112|0.76|0/112|56|
|0.15|2|Force drop|0/112|0.40|5/112|76|
|0.15|1|Force drop|0/112|0.34|21/112|73|
|0.30|2|Every pass|0/112|0.55|0/112|70|

At 1 mm/s all four reaches with thicker layers followed a missed opening of 2.9–6.4 mm². Halving the layer depth at 2 mm/s reduced peak travel but cost about 25 seconds. Inspecting every pass could still leave 0.55 mm of travel within one layer.

We then cut the [other 52 sites](../../../../benchmarks/laminotomy-gentle-evaluation.json) once on this support, after fixing two questions. Do layers of 0.15 mm reach the limit less often than layers of 0.30 mm? **We cannot tell.** They did in 0/416 trials against 3/416, but the three belong to three people and with each person counted once p = 0.25. Peak travel fell from 0.74 to 0.48 mm. How often do the thinner layers run out of time? In 20/416 trials, always when the robot believed the bone to be 0.5 mm thinner than it was. The median time was 74 s instead of 51 s. All three reaches came when the robot believed the slope to be 5° steeper than it was.

## Three questions fixed before testing L3 and L5

The [44 additional sites](../../../../benchmarks/laminotomy-levels.json) come from the same 11 people. We counted each person once in the [paired tests](EXAM.md), combining sites and phases within that person.

1. Would the opposite view avoid all reaches on steep sites? Yes, 0/76 versus 49/76 from the thin end (p = 0.004).
2. With both CT errors, would `wary` always reach 8 mm² without crossing the limit? It met the area target in all 352 attempts, but crossed the limit once.
3. With the exact slope, would tilted passes avoid every reach? Yes, 0/176 versus 25/176 with level passes (p = 0.002).

Only the four combinations of extreme CT errors were tested. Assuming that a policy knows when the opening is too small matters. In [CPU practice](DRY.md#does-estimating-the-hidden-area-reduce-harm-on-l4), a policy that counted only visible area kept cutting after it had opened enough bone. Realistic simulated flow can also delay inspection. These results do not establish a clinical safety margin.

## Check the results

Run these commands from the repository root in the Studio environment. They summarize the published trials without cutting again.

```sh
.studio-env/bin/python -m scripts.research.laminotomy_levels
.studio-env/bin/python -m scripts.research.laminotomy_gentle
```

[CT derivation and CC BY-SA 4.0 attribution](../CT_LAMINA.md#재현과-출처) · [CT errors](../../../../benchmarks/laminotomy-laminae-off.json) · [L4 development views](../../../../benchmarks/laminotomy-sight-development.json) · [L4 evaluation views](../../../../benchmarks/laminotomy-sight-evaluation.json) · [Passes](../../../../scripts/research/laminotomy_laminae.py) · [Sight lines](../../../../scripts/research/laminotomy_sight.py) · [Paired tests](../../../../scripts/research/laminotomy_levels.py)
