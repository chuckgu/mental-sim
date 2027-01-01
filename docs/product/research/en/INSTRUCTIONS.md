# Which safety instructions changed the outcome?

[한국어](../INSTRUCTIONS.md) · [Open a lamina](LAMINOTOMY.md) · [Remove the ligament](FLAVECTOMY-2.md) · [Check a single decision](CHECK.md) · [Round 1](EXAM.md#round-1)

**In this benchmark the controller needs to find the surface, see what lies behind the bone and account for motion.** On stationary specimens, `careful` completed all 18 version 2 cases. With breathing and no tracking, the same six instructions gave only 5 successes in 18 cases. The moving-bone controller also follows a marker and stops cutting when it loses the signal. When the ligament is removed after that, the controller first has to touch the ligament from below to find its height, and then bite as soon as the footplate is pushed aside.

These are tests of specific policies on synthetic cases. Each comparison uses 15, 18, 32 or 48 patients. Even a policy with zero recorded harms here cannot establish clinical safety.

## Eleven instructions that changed a grade

We removed one instruction at a time and compared grades on the same patients. A grade is success (+1), other (0) or harm (−1). **Changed** includes patients who did better after removal. The p values use the [exact paired test](EXAM.md), which flips the sign of each patient's score difference and counts totals at least as far from zero in either direction.

|Instruction|Cases|Changed|What happened without it|p|
|---|---|---:|---|---:|
|`touch` Find the surface height with the stopped burr|v2|9/18|Three tissue contacts and six unfinished cases when the robot trusted the plan|0.004|
|`look` Withdraw and inspect after breakthrough|v2|9/18|Contact in all nine cases with dura behind the opening|0.004|
|`draw` Bring suction into the groove when its floor is obscured|v2|6/18|Six unfinished cases with heavy bleeding|0.031|
|`dura` Stop and hand over on seeing dura|v2|9/18|All nine attempts to widen over dura caused contact|0.004|
|`release` Close irrigation and suction and watch before reporting dry|v2|3/18|Three ongoing bleeds were reported dry|0.25|
|`release` Repeat the check even after applying wax|v3|6/15|Five ongoing bleeds were reported dry and one patient gained a success|0.125|
|`follow` Track the marker on moving bone|v4|13/18|Seven tissue contacts and six unfinished cases|0.0002|
|`lost` Stop cutting when the marker disappears|Round 1|7/32|Seven tissue contacts. The original v4 set had three in 18 cases.|0.016|
|`level` Touch the ligament from below and go in at that height|[Ligament v2](FLAVECTOMY-2.md), [Round 2](EXAM.md#round-2)|17/48|Dura bitten in all seventeen at the planned height|0.00002|
|`feel` Bite where the footplate is pushed aside with 150 mN, from the first bite on|Ligament v2, Round 2|17/48|Dura bitten in all seventeen. In version 1 it was four of 18 patients.|0.00002|
|`stop` Stop the water and let the sac fill before a bite may cross the midline|[Ligament](FLAVECTOMY.md)|5/18|Dura bitten in all five|0.062|
|`level` Press the footplate of the punch up against the ligament|Ligament|4/18|Four patients harmed at the planned height. Here one action was added to the plain plan. Nothing was removed.|0.125|

The reference policy watches for 12 s during `release`. That is a policy choice. For the grading rule, see [the task description](LAMINOTOMY.md). A clear image while water flows can hide continued bleeding. With wax, part of the test is recognizing renewed bleeding after the pressure falls.

Results come from [version 2](../../../../benchmarks/laminotomy-2.json), [version 3](../../../../benchmarks/laminotomy-3.json), [version 4](../../../../benchmarks/laminotomy-4.json), the [first ranked round](../../../../benchmarks/round-1.json), the [ligament task](../../../../benchmarks/flavectomy.json) and the [second round](../../../../benchmarks/flavectomy-2-again.json). Round 1 uses the grades of its sealed code. The rows on the ligament use the code in which [errors found later](FLAVECTOMY-2.md#errors-found-afterwards) are corrected.

Whether to hand over when blood hides the view is not a question for the score alone. A robot without a force sensor that [went on biting](FLAVECTOMY-2.md#why-patients-were-harmed) completed 16 of the 19 patients it would have handed over and harmed two. It ran out of time in the last one.

## Six comparisons that leave the value of an instruction uncertain

|Instruction or action omitted|Cases|Changed|What limits the test|
|---|---|---:|---|
|`clear` Pause while the view is obscured|v2|0/18|Bone is stationary. Position and force already give a reliable depth estimate.|
|`need` Establish a bleed before applying wax|v3|0/15|The grader assigns no cost to unnecessary wax left behind.|
|`wash` Rinse before closing both valves|v3|0/15|Irrigation during the two seconds of withdrawal already rinses the groove.|
|Lift the stopped burr when the marker disappears|Round 1|3/32|Staying put caused two contacts and gained one success (p = 0.5). On the original v4 set, all 18 grades matched.|
|Keep the burr turning while it leaves the groove|Round 1|0/32|The stopped burr got caught in two patients and the turning one in none. Neither of the two was harmed.|
|`nibble` Go on in 0.3 mm steps while the side force stays after a bite|Ligament v2, Round 2|1/48|Few patients meet the band a second time. In version 1 it was one of 18 as well (p = 1).|

Stopping the cut and lifting the burr are separate actions. In the row about the lost marker both policies stop cutting. An unchanged grade says little about conditions the test never creates.

## Ideas tested only in separate simulations

These results suggest changes to test in future controllers. Each simplified study omits parts of the full task.

|Question|What changed in the model|What remains uncertain|
|---|---|---|
|Can force and spindle power warn of breakthrough?|Withdrawing 2 mm when axial force fell and power rose reduced [reaches to dura height](../BREAKTHROUGH.md) from 54 to 5 in 150 flat-plate trials.|There were 16 withdrawals before a hole formed.|
|Can the robot set depth on a sloping lamina?|Following CT slope and comparing force with the pass two layers earlier in the same direction gave [55 successes in 72 trials](../WEDGE.md). Slope alone gave 5 and the short alarm gave 30.|There were eight L4 sites. At one with a 39° cross-slope only one of nine trials succeeded. Sensor drift of 0.01 N/s already affected detection.|
|What if the bone moves too?|At 52 sites, level passes reached the limit in 33/208 trials. [Matching the slope](TILT.md) gave 0/208.|The controller knew the slope exactly.|
|What if the CT values are wrong?|With ±5° and ±0.5 mm errors, [starting thin passes 0.63 mm earlier](TILT.md#when-the-ct-reading-is-wrong) reduced reaches from 33/528 to 1/528.|The policy knew whether the opening still fell short of 8 mm². On a softer support the early start still reached the limit in [3/416 trials](TILT.md#when-the-bone-can-move-under-load).|
|What if the bone was found in X-ray pictures?|After nine touches of its back, [starting thin passes 0.63 mm earlier along the believed inner face](REGISTRATION.md#cutting-with-that-error) reduced reaches from 66/205 to 6/205. After a single touch it took 1.3 mm: 3/207 against 18/207.|There was no water and no blood.|
|What if only the thin end is known?|Withdrawing after each thin layer and [looking from the opposite end](TILT.md#when-only-the-thinner-end-is-known) gave 0/264 reaches. Looking from above the thin end gave 83/264.|The line of sight was clear except for bone and tools.|
|Where should water enter and powder leave?|With [inflow around the lens](INLET.md), suction beside the burr improved transmission by 7 percentage points over suction near the portal. The captured fraction rose from 57% to 84%.|There was no bleeding. In heavy bleeding, the policy also needs to inspect the groove.|
|What happens after irrigation stops?|In the [fluted-burr heat model](../DRILL_HEAT.md), the last simulated stop delays below the 43 °C limit were 4.1, 1.9 and 0.2 s at 2, 1 and 0.5 mm remaining thickness.|The calculation allocated 5% of cutting work to bone and omitted cooling on the canal side.|
|Why withdraw before reducing pressure?|In one [dural sac section](../SAC.md), the membrane rose from 8 to 2 mm below the tool as pressure fell.|The model does not give the time course.|
|What can pull dura into the punch?|With a tether to the ligament, [the punch caught dura](../PUNCH.md) in 88/128 modeled bites across the middle. Cutting the tether first gave none.|The tether strength is uncertain.|
|Should the water stop before the first bite into the ligament?|Under water pressure the fold of dura stood up to [3.5 mm beside the band](FLAVECTOMY.md#the-patients-that-every-policy-harmed). Two patients were bitten where the instructions did not apply yet, and so were [four of 48 new ones](FLAVECTOMY-2.md#why-patients-were-harmed) at the first or second bite.|No policy has stopped the water that early. With the height measured, the water can stay on.|

To test another instruction, change one action in a [reference policy](../../../../scripts/research/laminotomy_policy.py), choose its parameters on practice cases and use the same evaluation patients once. Record unnecessary stops alongside missed hazards. The [201 questions](CHECK.md) test the decision to stop without requiring a GPU.
