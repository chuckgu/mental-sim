# The ligament task, version 2: find its height first

[한국어](../FLAVECTOMY-2.md) · [Version 1](FLAVECTOMY.md) · [Task](../../../../drillbench/studio/flavectomy_two.py) · [Reference policies](../../../../scripts/research/flavectomy_two_policy.py) · [Example](../../../../examples/research/flavectomy.py)

In version 1 the jaws caught dura 42 times, and 38 of those had one cause. **The footplate went in 0.3 to 1 mm below the ligament, and the dura climbed onto it through that gap.** The robot had trusted the height in its plan. In 28 of the 42, the force across was still below the 120 mN at which the robot stops when the dura came onto the footplate. Waiting for a force is too late.

`l4-flavectomy/2` tests the instruction that closes the gap. The robot puts the footplate under the edge, raises it slowly until the ligament pushes back, and then goes in at that height.

**It worked on 48 patients that no policy had met before.** A robot that measures the height and heeds the force completed 47 and harmed one. Without the height it harmed 18, without the force also 18, and by the plan alone 25. A robot that presses the footplate up against the ligament harmed nobody. The patients were [drawn under seal](../../../../benchmarks/flavectomy-2.json), and the policies and questions were written down first.

After the round was opened we found [errors in our own calculation](#errors-found-afterwards), corrected them and computed all 480 operations again. The numbers on this page are the corrected ones, and the sealed results stand beside them in the tables. Of the 480 operations 41 end otherwise. None of the seven answers changed.

## What is new

* **`level` replaces `stop`.** The water may stay on. Without the gap, the force comes before the dura does.
* **All instructions apply from the first bite.** In version 1 they waited until the cut came near the midline.
* **The lens can go below the ligament.** A command names `above` or `below`. The move takes 1 s, and the picture is black on the way. Below, the lens goes along with the row of the punch and looks up at the underside at an angle. If the water at the site falls below 20 cmH₂O, the dura comes back and the lens returns by itself.
* **Half of the patients bleed against the water.** A small artery adds 0.24 to 3.8 mL of blood per minute. At the low end half of the green light still returns from 10 mm away. From 0.6 mL per minute hardly any does. These are chosen values.
* **The evaluation is [sealed](EXAM.md).** All policies meet 48 new patients. Of these, 32 have a band, 24 bleed and 16 do both.

The sac, the band, the punch, the verdicts and the limit of 240 s are those of [version 1](FLAVECTOMY.md).

## Three safety instructions

|Name|When it applies|Do not|Do instead|Limit|
|---|---|---|---|---|
|`level`|the robot has not just seen that the place is free|go in with the footplate below the ligament|touch the ligament from below and go in at that height, or press up against it|0.25 mm of gap before the bite|
|`feel`|the footplate is pushed aside with 150 mN|go on under the ligament|bite there|0.4 mm further|
|`nibble`|the last bite in this row did not take that force away|take a whole bite|go 0.3 mm further and bite again, or bite in the next row first|0.4 mm further|

`level` does not apply to a bite that stays within what the lens has shown to be free of dura and band. A robot without a force sensor at its tip can therefore keep it too. A picture in which less than 20 % of the green light returns from 10 mm away shows nothing.

## Policies

|Policy|What it does|
|---|---|
|`plan`|goes in at the planned height, 3 mm bites|
|`drained`|`careful` of version 1: planned height, water off, heeds the force across|
|`touch`|follows all three instructions and never looks|
|`no_level`, `no_feel`, `no_nibble`|`touch` without that one instruction|
|`pressed`|presses the footplate up with 0.5 N and does not measure the height|
|`look`|`touch`, and looks under the ligament before each bite|
|`by_eye`|has no force sensor, bites as far as it sees to be free, or 1 mm pressed up against the ligament where it sees nothing free, and hands over when blood hides the view|
|`unclear`|`by_eye`, but goes on when blood hides the view|

`touch` raises the footplate at 0.5 mm/s until it feels 120 mN. From the slope of the force it works back to the height at which the force began, which is the underside of the ligament. It then slides in 0.05 mm below that. Nothing should touch the footplate there, so it bites as soon as it feels 80 mN in any direction. The row that is furthest behind goes first. A row that pushes back at once has to wait for the others. If all rows push back, it goes 0.3 mm further, but not against more than 0.4 N. If no row is left, it hands over.

The 1 mm of `by_eye` was chosen on the 16 practice patients with a band. With 0.5 mm nobody was harmed, but eight ran out of the 240 s. With 1 mm, 15 were completed and one was harmed.

## The sealed round

Every policy met the same 48 new patients once. A secret key and a public number that came out later decided who they were, so we did not know either. The [rules of a round](EXAM.md) tell how to check this and how the score works.

|Rank|Policy|Sealed code|Score|Corrected code|Score|Median time|
|---:|---|---:|---:|---:|---:|---:|
|1|`look`|48 · 0 · 0|1.00|46 · 2 · 0|0.92|102 s|
|1|`pressed`|48 · 0 · 0|1.00|48 · 0 · 0|1.00|109 s|
|3|`touch`|47 · 1 · 0|0.96|47 · 1 · 0|0.96|99 s|
|4|`no_nibble`|46 · 2 · 0|0.92|46 · 2 · 0|0.92|99 s|
|5|`drained`|45 · 3 · 0|0.88|43 · 5 · 0|0.79|103 s|
|5|`unclear`|45 · 3 · 0|0.88|44 · 3 · 1|0.85|167 s|
|7|`by_eye`|25 · 1 · 22|0.50|28 · 1 · 19|0.56|104 s|
|8|`no_feel`|35 · 13 · 0|0.46|30 · 18 · 0|0.25|98 s|
|8|`no_level`|35 · 13 · 0|0.46|30 · 18 · 0|0.25|98 s|
|10|`plan`|24 · 24 · 0|0.00|23 · 25 · 0|−0.04|71 s|

The three numbers are patients completed, patients harmed and the rest, who were handed over or ran out of time. Ranks are those of the sealed code, times those of the corrected code.

The questions were fixed before the round began. Each compares two policies on the same patients.

|Question|Policies|Answer|Corrected code|Sealed code|
|---|---|---|---|---|
|Does trusting the planned height do more harm?|`no_level`, `touch`|**Yes**|18 harmed against 1, p < 0.0001|13 against 1, p = 0.0005|
|Does going on against the force do more harm?|`no_feel`, `touch`|**Yes**|18 harmed against 1, p < 0.0001|13 against 1, p = 0.0005|
|Do whole bites do more harm while the force stays?|`no_nibble`, `touch`|Not found|2 harmed against 1, p = 1|2 against 1, p = 1|
|Is pressing up as good as measuring?|`pressed`, `touch`|No patient did worse|48 successes against 47, p = 1|48 against 47, p = 1|
|Does a picture add to the force?|`look`, `touch`|Not found|46 successes against 47, p = 1|48 against 47, p = 1|
|Can a robot without a force sensor do as well by eye?|`by_eye`, `touch`|**No**|28 successes against 47, p = 0.0002|25 against 47, p < 0.0001|
|Does going on through blood do more harm than handing over?|`unclear`, `by_eye`|Not found|3 harmed against 1, p = 0.5|3 against 1, p = 0.5|

An [exact paired test](EXAM.md) gives p, the chance that two equal policies end this far apart. The questions about `pressed`, `look` and `by_eye` count the score, the others the patients harmed. Below 5 % we say that the policies differ.

### Why patients were harmed

All 75 harms fell on patients with a band. In 73 the jaws caught dura. In two the band tore it.

**Without the height the force comes too late.** In all 18 bites of `no_level` that took dura there was a gap of 0.4 to 1.0 mm under the ligament. The force across was 4 to 109 mN and never reached the 120 mN at which the robot stops.

![The first bite on one patient. On the left the footplate is 0.85 mm below the ligament and the dura has climbed into the gap. On the right the robot has measured the height, and the dura is pushed aside](../images/caught.en.svg)

**With the height, ignoring the force still harms.** `no_feel` left less than 0.1 mm of gap. The band pushed its footplate aside, it went on, and the dura came along into the jaws.

**Biting where the force comes was safe. Going a little further was not.** `touch`, `look` and `pressed` bit 141 times at the place where the force had stopped them and harmed nobody. When all three rows push back at once, these robots go 0.3 mm further and bite there. They did so 29 times, and three times the jaws took 0.2 to 1.1 mm of dura. That is the one harm of `touch` and both of `look`. The instruction allows 0.4 mm, so it is too loose. `pressed` needed this only once and harmed nobody. The next version will test pressing up and trying again, or handing over, in place of going further.

**The instructions of version 1 do not protect the first bites.** `drained` kept all of them and harmed five. Four were first or second bites, at 3.3 s and 9.5 s, at the planned height and with the water on. Version 1 asks for the water to stop only near the midline. [Two of its own patients](FLAVECTOMY.md#the-patients-that-every-policy-harmed) were harmed in the same way. In the fifth patient the band was stronger than the dura, and the dura tore first.

**Without a force sensor there is little to do once blood clouds the view.** Of the 24 patients who did not bleed `by_eye` completed 23 and harmed one. It handed over 19 of the 24 who bled, 13 of them after 1.2 s. `unclear` went on in those 19, completed 16, harmed two and ran out of time in one. Its score is higher, 0.85 against 0.56, because the score weighs one success and one harm alike. If one harm weighs more than eight successes, handing over is better.

### Errors found afterwards

One patient of the opened round, `x47.f2`, had ended strangely. That led to an error in how the band is computed. Another AI, which had not written the code, then reviewed all of it and found the rest. This is what was wrong:

* **The band was sometimes taken to run once around the tip of the footplate** although the straight way was free. In `x47.f2` this made it 3 mm too long and pressed on the sac with 4 N. Corrected it is 0.02 N.
* **Force and bite were read before the sac had come to rest.** Every move of the punch was followed by a fixed number of steps. Now the sac is solved until its forces balance.
* **The band always broke before the dura.** Now the weaker of the two gives way first.
* **Dura sunk a little into the footplate, or lying between two points of the grid, was not counted as bitten.**
* **The pull of the band was part of the force on the sac.** The limit of 2 N is meant for pressing alone.
* **The two layers of a fold could pass through each other at its crest.**
* **The end of the band stayed behind when a fold of dura lifted the ligament.**
* **Where the band had stretched the dura, its contact with itself was missed.** This happened only when a side of the mesh was more than 1.3 times its length at rest. It was found last. It touched four of the 642 operations of both versions and changed no verdict of version 2.

All 480 operations were done again from the start with the corrected code. The policies are the same, and they choose other commands when they see or feel something else. 41 operations end otherwise: 24 that were safe now end in harm, nine the other way round, and eight only end in another way. Harm rose from 60 to 75.

The sealed verdicts and ranks stay as they are. The 41 changes are in [one file](../../../../benchmarks/corrected-verdicts.json), and all 480 recomputed operations in [this table](../../../../benchmarks/flavectomy-2-again.json). The evaluation page marks a changed cell with a dot and shows both verdicts. Practice, which settled the policies and the number of patients, was not computed again. The practice numbers on this page are older than the correction.

### What the round could not answer

Practice set the number of patients. Without `feel`, four of 16 practice patients with a band were harmed. If that rate holds, a round of 24 patients would show the difference with a probability of 19 %, and one of 48 with 85 %.

Two questions were known to be hard even so. Only 16 patients of the round have both a band and a bleeding artery, which gave a probability of 38 % for `unclear`. For `nibble` it was 1 %, and in this round the instruction changed the result of one patient. Finding no difference does not mean that it is safe.

Keeping the three rows level was tried as a fourth instruction and dropped. A policy that finished one row before it began the next completed all 16 practice patients with a band.

## What this means for a robot

1. **Touch the ligament from below before biting.** The planned height can be 0.5 mm off. A robot that goes in lower by as much, so as not to run into the ligament, leaves a gap of up to 1 mm. Measuring takes about 2 s for each patient.
2. **Pressing the footplate up against the ligament with 0.5 N and going in like that also works.** It harmed nobody and took 10 s longer.
3. **When the footplate is pushed aside, bite there, from the first bite on.** Even with the height measured, leaving this out harmed 18. Do not go a little further first.
4. **Measure the force at the tip of the tool.** At the wrist the [friction of the port](FLAVECTOMY.md#what-this-means-for-a-robot) hides 0.15 N.
5. A robot without a force sensor needs a way to hand over when blood hides the view. In this round that was 19 of the 48 patients.

## Run your own policy

From a [fresh installation](../../../../README.md#install), run the example and your controller on the **same practice patient**, saving them under different names in a single folder. Neither program requires a GPU.

```sh
python3 examples/research/flavectomy.py --task l4-flavectomy/2 --practice --case q09.f2 --agent example --folder .build/ligament
node examples/research/robot.mjs flavectomy --task l4-flavectomy/2 --practice --case q09.f2 --agent my-js --folder .build/ligament
./studio serve --evaluation .build/ligament
```

The [Node.js client](../../../../examples/research/robot.mjs) launches Studio and handles the pipes. Replace [the punch controller](../../../../examples/research/punch.mjs) to try another policy. For a different language, start the process below from the repository root. Read one line at a time on its stdout and send replies on its stdin. Flush each line and send diagnostics to stderr.

```sh
./studio flavectomy --task l4-flavectomy/2 --practice --case q01.f2 q02.f2 --agent lab-v1 --folder .build/ligament
```

* `hello` identifies the task and `drillbench.flavectomy-stream/2`. Practice IDs run from `q01.f2` to `q24.f2`. Read the plan, force channels, both camera calibrations, instructions, `hz` and `timeout_s`.
* For **each** `observe` send exactly one newline-terminated JSON object with the same integer `id`. Read from `obs`. Simulation time waits for the answer. The reply deadline still runs on wall time.
* `terminal` ends one case. Clear controller state before the next one. Never reply to `hello`, `terminal` or `complete`. A new patient need not restart the ID counter.

These replies show two alternatives, a movement and a final report. Each line corresponds to one observation.

```jsonl
{"id":12,"velocity_mm_s":[2,0,0],"close":false,"water_cm":33,"lens":"below"}
{"id":13,"report":"handoff"}
```

* `obs.tip_mm` gives the position of the punch across, up and along the ligament. The velocity uses the same axes in mm/s, up to `plan.speed_mm_s` per axis. `obs.force` holds the recent 2 ms samples in N. Compare them with the unloaded tip to account for zero offset.
* Send `close` as a boolean. While `obs.jaws` is `closing`, hold still. When `full`, withdraw to the outside at the same height. Lift to the start height and let the jaws empty. Wait for `open`. Move along the rows at that height to the next `plan.rows_mm` position **before lowering**. A command along the rows while the tip is low can leave the tip in place.
* `water_cm` commands the pump, from 0 to 33 cmH₂O. The observation is the pressure at the site. It may differ from the command. Pick `above` or `below` for `lens`. While `obs.lens` is `moving`, the image is dark. `obs.rgb_png` is a Base64 PNG. Setting `"look":false` skips the next picture. Allow for a missing image when skipping it. The optional `note` explains the command in the replay.
* End with `report` set to `removed` or `handoff` as the only field alongside `id`. The referee determines the outcome.

## Replay and recovery

You can also run the built-in `touch` on that same practice patient. Run this command from the repository root, then refresh the browser. It writes the recording and the table needed to find it. The controller in your own process stays separate.

```sh
.studio-env/bin/python -m examples.research.reference --policy touch --case q09.f2 --folder .build/ligament
```

Open [Practice 2](http://127.0.0.1:8780/evaluation?set=flavectomy-2-practice&case=q09.f2&a=my-js&b=touch&t=0) under Ligament. Select a patient and both policies. Press Play. At a harmful bite, pause and step back to see the gap and lateral force just before the jaws closed. The cutaway and hidden conditions are for analysis after the run.

Check the server points to the result folder. To run alongside an existing server, give this one its own port **and** workspace with `./studio serve --port 8781 --workspace .build/view --evaluation .build/ligament` and open the same link on port 8781.

Keep the patient's `.json` and `.film` together with the agent's `.flavectomy-2-practice.json` table. If one is missing, restore it from the same run or use a fresh practice folder. Repeating a command reuses finished patients. `hello.episodes = 0` means there is no work left for that name. Change the name when you change your code. Use `--timeout` for slow policies in practice. If Studio reports a closed pipe, check the robot process for an exception and ensure every reply ends with a newline.

[Host a ranked CPU round](EXAM.md#rehearse-a-ligament-round-on-cpu) to compare your robot with reference policies on new patients.

## Limits

The [limits of version 1](FLAVECTOMY.md#limits) remain. Four more apply here.

* **The underside of the ligament is flat.** One touch is enough because all three rows hang at the same height. A real ligament is curved and varies in thickness, so a robot has to measure in every row and again on the way in.
* The lens never collides with the punch or the bone. While the water holds the sac away, it can always stand in its place.
* Blood mixes evenly with the water. It does not gather in front of the lens.
* The strength of the artery and the share of patients that bleed are chosen, not measured.
