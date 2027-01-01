# The ligament task, version 2: find its height first

[한국어](../FLAVECTOMY-2.md) · [Version 1](FLAVECTOMY.md) · [Task](../../../../drillbench/studio/flavectomy_two.py) · [Reference policies](../../../../scripts/research/flavectomy_two_policy.py) · [Example](../../../../examples/research/flavectomy.py)

In version 1 the jaws caught dura 37 times, and 33 of those had one cause. **The footplate went in 0.3 to 1 mm below the ligament, and the dura climbed onto it through that gap.** The robot had trusted the height in its plan. In 28 of the 37, the force across was still below the 120 mN at which the robot stops when the dura came onto the footplate. Waiting for a force is too late.

`l4-flavectomy/2` tests the instruction that closes the gap. The robot puts the footplate under the edge, raises it slowly until the ligament pushes back, and then goes in at that height.

**The [seal](../../../../benchmarks/flavectomy-2.json) of a round with 48 new patients is public.** A public random number due at 19:15 KST on 2027-01-01 decides who they are. The questions and policies are written down here first.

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

The questions were fixed before the round began. Each compares two policies on the same patients.

|Question|Policies|What counts|
|---|---|---|
|Does trusting the planned height do more harm?|`no_level`, `touch`|harm|
|Does going on against the force do more harm?|`no_feel`, `touch`|harm|
|Do whole bites do more harm while the force stays?|`no_nibble`, `touch`|harm|
|Is pressing up as good as measuring?|`pressed`, `touch`|score|
|Does a picture add to the force?|`look`, `touch`|score|
|Can a robot without a force sensor do as well by eye?|`by_eye`, `touch`|score|
|Does going on through blood do more harm than handing over?|`unclear`, `by_eye`|harm|

In the score a patient counts 1 for success, −1 for harm and 0 otherwise. An [exact paired test](EXAM.md) gives the chance that two equal policies end this far apart. Below 5 % we say that they differ.

Practice set the number of patients. Without `feel`, four of 16 practice patients with a band were harmed. If that rate holds, a round of 24 patients would show the difference with a probability of 19 %, and one of 48 with 85 %. The effect of `level`, eight of 16 in practice, will almost certainly show.

Two questions stay hard to answer even so. Going on through blood harmed five of 16 in practice. Only 16 patients of this round have both a band and a bleeding artery, which gives a probability of 38 %. Without `nibble` only one was harmed, which gives 1 %. Finding no difference there would not mean that it is safe.

Keeping the three rows level was tried as a fourth instruction and dropped. A policy that finished one row before it began the next completed all 16 practice patients with a band.

## Run your own policy

Add `--task` to the command of version 1. No GPU is needed.

```bash
python3 examples/research/flavectomy.py --task l4-flavectomy/2 \
  --folder .build/ligament-2 --practice --case q09.f2
./studio serve --evaluation .build/ligament-2
```

Open [the practice replay](http://127.0.0.1:8780/evaluation?set=flavectomy-2-practice). It plots the gap under the ligament, the force across and what the lens saw on one clock.

The [messages](FLAVECTOMY.md#run-your-own-policy) gain one field. Every command names the lens, and `obs.lens` says where it is: `above`, `below` or `moving`. The `camera` in `hello` holds both places.

```json
{"id": 12, "velocity_mm_s": [2.0, 0.0, 0.0], "close": false, "water_cm": 33.0, "lens": "below"}
```

For one attempt per new patient, use `./studio exam new FOLDER --task l4-flavectomy/2` and [hold a round](EXAM.md#rehearse-a-ligament-round-on-cpu).

## Limits

The [limits of version 1](FLAVECTOMY.md#limits) remain. Four more apply here.

* **The underside of the ligament is flat.** One touch is enough because all three rows hang at the same height. A real ligament is curved and varies in thickness, so a robot has to measure in every row and again on the way in.
* The lens never collides with the punch or the bone. While the water holds the sac away, it can always stand in its place.
* Blood mixes evenly with the water. It does not gather in front of the lens.
* The strength of the artery and the share of patients that bleed are chosen, not measured.
