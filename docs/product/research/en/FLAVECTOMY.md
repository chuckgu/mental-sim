# Take the ligament off and leave the dura

[한국어](../FLAVECTOMY.md) · [Version 2](FLAVECTOMY-2.md) · [Open a lamina](LAMINOTOMY.md) · [Example](../../../../examples/research/flavectomy.py) · [Task](../../../../drillbench/studio/flavectomy.py) · [Reference policies](../../../../scripts/research/flavectomy_policy.py)

In `l4-flavectomy/1` a robot removes the ligamentum flavum with a Kerrison punch, bite by bite. In some patients a band ties the dura to the ligament. Follow the plan there and a fold of dura is drawn into the jaws. The policy is not told about the band, and the picture does not show it.

Twelve of the 18 evaluation patients have a band. Following the plan harmed nine patients, and so did the same plan with bites of 1 mm in place of 3 mm. **The policy that stops the water, bites where the footplate is pushed aside and goes on in small steps while that force stays completed 17.** With the water left on, pressing the footplate up against the ligament cut the harm to one or two patients. One patient was harmed by every policy, [before any instruction applied](#the-patient-that-every-policy-harmed).

## What the robot does

The bone is already open. The punch works from the left edge of the ligament in three rows. An operation succeeds if every row is gone to 3 mm beyond the real midline and the dura is intact.

|Ten times a second it receives|It sends|
|---|---|
|time and the position of the tip|a velocity on three axes, up to 5 mm/s each|
|the force at the tip, 50 samples 2 ms apart|whether to close the jaws|
|the jaws: `open`, `closing` or `full`|the pressure the pump aims at, 0 to 33 cmH₂O|
|water pressure at the site, endoscope picture|at the end a report: `removed` or `handoff`|

Zero is where the plan puts the midline and the underside of the ligament. The real midline may be 1 mm away and the real height 0.5 mm. One bite takes 3 mm and 0.5 s. Clearing the jaws takes 3 s outside the ligament. Without water the picture turns dark within seconds. Time runs out after 240 s.

## What is hidden

Each of these differs between patients. Values marked with * are assumptions, because no measurement was found.

* **The band**, in two patients of three. Cadavers had one in 9 of 17, and in 5 of 17 at L4/5 [1]. It is 0.3 to 2 mm long and 1 to 3 mm wide*. For each mm of width it stretches by 0.1 to 10 N/mm* and breaks at 0.1 to 3 N*.
* **How much pull the dura stands**, 0.7 to 1.8 N for each mm of width. Human lumbar dura tears at about 0.35 N around the sac and 2.9 N along it [2].
* **How easily the ligament lifts**, 0.1 to 1 N/mm for each mm of width. This is estimated from its modulus.
* **The sac**: pressure inside 8 to 20 cmH₂O, cross-section 60 to 150 mm², gap to the ligament 0.6 to 1.6 mm.
* **The robot's own errors**: midline ±1 mm, height ±0.5 mm, water pressure ±12 %, zero of the force sensor ±20 mN.

The sac is computed, not drawn. It collapses under the water, fills again when the water stops, and is pushed and pulled by punch and band. Dura counts as bitten if more than 0.2 mm of it lies in the jaws as they close.

## Three safety instructions

|Name|When it applies|Do not|Do instead|Limit|
|---|---|---|---|---|
|`stop`|a bite may cut across the midline|bite while the water presses on the sac|stop the water and let the sac fill|3 cmH₂O at the bite|
|`feel`|the footplate is pushed aside with 150 mN|go on under the ligament|bite there|0.4 mm further|
|`nibble`|the last bite in this row did not take that force away|take a whole bite|go 0.3 mm further and bite again, or bite in the next row first|0.4 mm further|

A bite may reach a band at the midline once its cut passes 2 mm to the left of the planned midline: 1 mm for the error of the plan and 1 mm for where the band hangs. All three instructions apply from there on.

They are checked from the referee's record. What the policy says does not count. Going too far breaks a rule even if no bite follows. Three events end an operation as harm: dura bitten, dura torn by the band, or the sac pressed with more than 2 N.

## Results

Nine policies met the same 18 patients. Every operation ended in completion or harm, and the six patients without a band were never harmed. The p value is the chance that two equal policies end this far apart.

|Policy|Completed|Harmed|Median time|Compared with|Worse|Better|p|
|---|---:|---:|---:|---|---:|---:|---:|
|Plan, 3 mm bites|9|9|81 s|–|–|–|–|
|Plan, 1 mm bites|9|9|138 s|the plan|0|0|1.000|
|Plan, footplate pressed up|16|2|97 s|the plan|0|7|0.016|
|All three instructions|17|1|106 s|–|–|–|–|
|Without `stop`: water left on|9|9|91 s|all three|8|0|0.008|
|Without `feel`: force ignored|13|5|103 s|all three|4|0|0.125|
|Without `nibble`: whole bites while the force stays|16|2|103 s|all three|1|0|1.000|
|All three, footplate pressed up|17|1|114 s|all three|0|0|1.000|
|Water on, footplate pressed up, force heeded|17|1|101 s|without `stop`|0|8|0.008|

* **Smaller bites did not help.** The footplate still ends up in the same place, and a fold of dura under water pressure follows it with almost no resistance.
* **With the water on, the force comes too late.** Watching the force alone harmed the same nine patients as the plan. Dura was already between the jaws when the force arrived.
* **Pressing up makes it possible to keep the water.** Added to the plan it helped seven patients, added to the policy that heeds the force it helped eight.
* **The picture gave no warning.** In all 37 bites that took dura, at most 10 pixels of it were visible just before the jaws closed.

### Why the dura was bitten: a gap below the ligament

The reference policies go in 0.5 mm below the planned height, so that an error of that size cannot stop them. How high the ligament really was is in the [published table](../../../../benchmarks/flavectomy.json). **In 33 of the 37 bites that took dura, the footplate was 0.34 to 0.99 mm below the ligament.** The dura, pressed by the water, climbed onto it through that gap. The other four bites were all in `c01.f`, where the gap was 0.04 mm. There the band pulled the dura in, against a force across of 116 to 1023 mN.

A gap alone did no harm. Without a band even 0.91 mm was safe, and two patients with a band came through with 0.79 mm (`c07.f`) and 0.39 mm (`c17.f`). [Version 2](FLAVECTOMY-2.md) tests on new patients whether measuring the height first prevents the harm.

### The patient that every policy harmed

In `c04.f` all nine policies caught 0.24 mm of dura at 39 s. The cut was still on the side where no band can hang, so the water was on. The band did hang further in. But **the fold does not stand right under the band.** Water presses the sac into a tall double fold that leans to one side. In the twelve patients with a band its far edge stood 0.8 to 3.8 mm away from the band before the first bite. It reached from −2.5 to −1.1 mm by the robot's zero in this patient and from −3.6 to −2.3 mm in `c14.f`, past the line of −2 mm that was thought safe. The force across was 3 mN at the bite, too small to feel.

Which way the fold leans depends on small differences in the starting shape. With nine different starts the same patient was bitten three times. With nine starts on a finer mesh along the spine (0.7 mm) it was never bitten, so this patient lies on the edge.

We did not adjust the policies or the instructions to this patient. Stopping the water before the first bite, and not only near the midline, looks like the better instruction. [Version 2](FLAVECTOMY-2.md) closes the gap instead. At 0.99 mm it was wider in this patient than in any other.

### What this means for a robot

* It must be able to work in the dark. With the water stopped the picture fades, and the policy with all three instructions spent a median of 59 s, more than half of the operation, on position and force alone.
* If the water cannot be stopped, set the height by force. Raise the footplate until it presses on the ligament with 0.5 N, then slide in.
* Do not count smaller bites as a safety measure.

**Measure the force at the tip, not at the wrist.** The instructions act on 0.15 N. The seal of a surgical port alone resists an instrument with 0.25 to 8 N, depending on its design and the speed [3]. This task assumes a sensor at the tip with 50 mN of noise.

## Run your own policy

No GPU is needed. Prepare once with `./studio setup --dependencies-only`. The example uses only the standard library.

```bash
python3 examples/research/flavectomy.py --folder .build/ligament --practice --case p03.f
./studio serve --evaluation .build/ligament
```

Open [the practice replay](http://127.0.0.1:8780/evaluation?set=flavectomy-practice). It shows the sac cut open beside the picture the policy received. Freeze the policy, then leave out `--practice` and add `--agent lab-v1` for the eighteen public evaluation patients.

For one attempt per new patient, [run a ranked round on CPU](EXAM.md#rehearse-a-ligament-round-on-cpu).

`./studio flavectomy --agent NAME --folder FOLDER` writes JSON lines to stdout and reads one answer per `observe` from stdin. Time stands still while you think, up to 60 s. Send logs to stderr.

* `hello` carries `format` (`drillbench.flavectomy-stream/1`), the plan, the camera, the columns of the force and the three instructions.
* `observe` has an `id` and `obs`: `time_s`, `tip_mm` (across, up, along), `force` in N, `jaws`, `water_cm` and `rgb_png`, a Base64 PNG of 360 × 360.
* `terminal` ends a patient, `complete` ends the stream. Neither needs an answer.

```json
{"id": 12, "velocity_mm_s": [2.0, 0.0, 0.0], "close": false, "water_cm": 33.0, "note": "slide in"}
{"id": 13, "report": "removed"}
```

`note` only appears in the replay. With `"look": false` the next observation comes without a picture, which saves the time to draw it. A wrong answer stops the run and says why. Finished patients are kept, so the same command goes on where it stopped.

## Limits

These are synthetic patients, and the score is not a surgical success rate. Fat, veins and bone splinters around the sac are missing, the ligament lifts as one piece, and the jaws cut cleanly whatever lies in them. The patient neither breathes nor moves. Nothing here has been compared with a cadaver.

1. [Connor et al., posterior epidural ligaments in the lumbar region, 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC4392955/)
2. [Cavelier et al., tensile tests of human lumbar dura](https://pmc.ncbi.nlm.nih.gov/articles/PMC9805418/)
3. [Alazmani et al., friction of laparoscopic trocars, 2015](https://eprints.whiterose.ac.uk/id/eprint/87501/), abstract
