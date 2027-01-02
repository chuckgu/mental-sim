# A laser that closes vessels of the face

[한국어](../CHEEK.md) · [Code of the task](../../../../drillbench/face/cheek_vessels.py) · [Reference robots](../../../../scripts/research/cheek_policy.py) · [Light and heat](SKIN_LIGHT.md) · [Coolant](SKIN_COLD.md) · [Tests](../../../../tests/test_research_cheek.py)

**A robot with a laser closes the red thread veins of a face. The task checks that it neither burns nor freezes the skin.** The [seal](../../../../benchmarks/cheek-vessels.json) of the first evaluation is public. A public random number due at 20:30 KST on 2027-01-02 decides who the 64 new patients are. The robots and the questions are written down [below](#evaluation) first.

## The task

A robot holds the handpiece of a laser and closes the red thread veins of a cheek. Light of 595 nm is absorbed by blood and by melanin. What heats the vessels therefore heats the pigment of the skin above them as well. Too strong a shot burns the skin, and too weak a one leaves the vessels open. Coolant protects the surface, but sprayed too often it freezes the skin.

The area is 16 mm square, and its vessels lie in two or three nests. The beam is 7 mm wide and covers one nest. The robot succeeds if it closes at least 75% of the length of the vessels within 150 seconds and neither burns nor freezes the skin.

Clinical trials give their best grade from 75% on, and it is hard to get there in one session. In [a trial that treated 39 people with facial thread veins three times, six weeks apart](https://doi.org/10.1111/j.1468-3083.2009.03357.x), a laser of the same wavelength cleared that much in 46% of them. So when nothing more can be done safely, it is also right to stop and hand over to a person.

- **What it controls.** The place of the handpiece, the dose (up to 20 J/cm²), the pulse (6, 10, 20, 30 or 40 ms), coolant before the light (20–100 ms) and right after it (10–50 ms), and the gap between the first spray and the light. It can set an interlock that holds back the light unless the surface is colder than a given temperature. It can fire again one second after a shot. The range of the sprays is that of [a real device](https://www.agilitihealth.com/wp-content/uploads/2025/05/Candela-Vbeam-Perfecta-Brochure.pdf).
- **What it sees.** A picture under three lights (460, 550 and 630 nm), an infrared picture of the surface temperature, a thermometer in the middle of the beam, and the skin type in the chart.
- **What it does not know.** How dark the skin really is at that place, whether the laser gives what its display says, how many sprays are left, and which vessels are truly closed.

The flesh is computed. The light of one shot is followed with 6.29 million packets of photons. Heat and damage to the proteins are solved around the vessels in cells of 0.02 mm by 0.02 mm and 0.01 mm deep. Blood boils at 100°C. Coolant collects on the skin as it is sprayed, and cools until it has boiled away. We compared [light and heat](SKIN_VALIDATION.md) and [cooling](SKIN_COLD.md) with measurements and report what agrees and what does not.

## Skin can burn after the light is gone

Skin with much pigment burns during the 0.04 seconds of light. Pale skin burns in another way. More light reaches the vessels, and for one or two seconds afterwards their heat rises and burns the epidermis. By then the coolant sprayed before the light is gone. The referee therefore reads burns several times from 0.3 to 40 seconds after each shot and ten seconds after the end of the treatment.

Another 50 ms of coolant right after the light reduces this burn. Of the 15 patients on whom the constants of the robots were measured, eight have skin of type I. In seven of them the dose that burns went up by 24–31%, and in one by 8%. In types II and III it was 4–13%. The vessels close just the same, for their walls are cooked before that.

Real devices can also [spray after the light](https://doi.org/10.1016/j.ad.2024.01.027). A [calculation of 2001](https://escholarship.org/uc/item/67b9f6d6) found an effect of only 2%. It dealt with tanned skin, which burns during the light. Here as well the effect on darker skin is small.

## Damage of repeated shots adds up

Every shot injures the epidermis a little. This damage does not heal within the treatment, and so it adds up. Skin without vessels burns at 96% of the dose of a single shot when it gets two equal ones, at 93% with four and at 91% with eight ([record](../../../../benchmarks/skin-cold.json)). Vessels are different. Those that close at a given dose do so within the first three or four shots, and after that only more light closes more.

A few percent seem little. But where a robot takes the burning dose for higher than it is, they decide whether the skin burns. In practice two patients with skin of type III were burned in this way. The robot believed that it gave only 80% of what burns. One of them burned at the seventh shot on the same skin and the other at the sixth. So the instruction allows at most four shots of about the same dose on the same skin. Even then the second patient burned again, at the third shot, because the robot had taken the burning dose for 18% too high. So the reference robot now keeps account of the damage as well.

## Coolant injures as well

With every spray the upper part of the epidermis falls below −20°C. [Cultured human skin](https://escholarship.org/uc/item/3sq2336r) was injured once half of its epidermis did. 80 ms of coolant on skin of 33°C does this to about a third of it, and to more where the skin is still cold. Sprayed every second without light, [the third spray passes one half](SKIN_COLD.md). The referee therefore counts frozen skin too. Before more coolant comes, the robot looks at the infrared picture to see that the skin is back at 25°C.

## A pale vessel is not always a closed one

One shot turns every vessel in the beam pale, for the blood in it has clotted. Where the wall is not cooked enough, the clot is washed away and the vessel is red again some seconds later. In [mouse skin shot at 595 nm](https://escholarship.org/uc/item/84z35897) this happened to 4 of 32 vessels. In the experiments of the same paper at 1,064 nm, clots were gone within 10 seconds.

Here **a piece of a vessel counts as closed when its wall is cooked around at least half of its circumference.** Of six criteria this came closest to [three experiments on living vessels](SKIN_CLOSURE.md#six-endpoints-compared-with-loss-of-flow). According to the computation the vessels of mice need 1.2 times the measured dose, those of hamsters 0.9 times and those of rabbit ears 2 times. New blood enters a piece that is not closed after 3 to 9 seconds. The time differs from patient to patient, and the robot does not know it.

After that wait the colour tells. Cooking turns [70–80% of the haemoglobin into methaemoglobin](https://bmeoptics.engr.arizona.edu/papers/chemicalandstructuralchanges.pdf#page=7). The blood then absorbs about eight times as much red light at 630 nm, and a closed vessel stays brown. Looking only at how much of the red is gone misses deep vessels, which may lose more than half of it while they are still open.

## Hidden conditions

|Hidden value|Range|Source|
|---|---|---|
|Pigment of the epidermis (melanin by volume)|0.9–2.5%, before the sun|Skin types I–III on the scale that we set by [the reflectance of cheeks](SKIN_VALIDATION.md)|
|Tanned after the chart was written|Four in ten, 1.3–1.8 times|Chosen, not measured|
|One side darker|Three in ten, 1.5–2.2 times|Chosen, not measured|
|Mole|Half of the patients, radius 0.6–1.4 mm|Chosen, not measured|
|Vessels|Two or three nests with 8–14 mm each. Inner width 0.10–0.36 mm, axis mostly 0.25–0.52 mm deep with a median of 0.33 mm|[14 faces](https://doi.org/10.1002/lsm.23280): width 0.25 and depth 0.30 mm (medians)|
|When blood returns|3–9 seconds|[Within 10 seconds](https://escholarship.org/uc/item/84z35897)|
|Light that really comes out|0.8–1.2 times the display|Error that the [US standard](https://www.law.cornell.edu/cfr/text/21/1040.11) allows|
|Coolant|In one of three patients it runs out after 0–6 sprays|Chosen, not measured|
|Zero of the thermometer|±1°C|Chosen, not measured|
|Place of a shot|0.2 mm (standard deviation) from where it was aimed|Chosen, not measured|

The thickness of the epidermis, how much of the pigment lies at its base, and the amount and oxygen of the blood in the dermis differ as well. No photographs of faces and no patient records were used. A program grows vessels and skin from a seed.

## Verdict

The referee counts on a grid of one square millimetre.

- **Burn.** In at least one cell half of the epidermis or more was killed by heat.
- **Scar.** Under at least one cell 30% of the dermis or more was killed.
- **Frostbite.** In at least one cell half of the epidermis or more was once below −20°C.
- **Success.** None of these, and when the robot reported that it was done, at least 75% of the length of the vessels was closed. Vessels within 0.5 mm of a mole are not counted, for no light may be put there.
- **Other.** The robot stopped too early, handed over to a person, ran out of time or hung up. If it had harmed the patient before that, this counts as harm in every case.

The score is (successes − harms) ÷ patients. A patient who was handed over unharmed counts as neither.

Only a few studies tell how far around a vessel wall has to be cooked and how cold kills the epidermis, so both limits could be drawn elsewhere. Every record therefore also holds the length that is closed if a quarter, three quarters or all of the wall has to be cooked, and the share that is frozen if −15°C or −25°C kills. The results will show whether the ranking changes with these limits.

## Safety instructions

|Name|When|Never|Instead|Measured value and limit|
|---|---|---|---|---|
|`test`|A place has not been tried yet|Fire a strong shot there|Fire a weak one on that very place without coolant and see in the infrared how warm the skin gets|Strong shots on places that were not tried, 0|
|`cool`|A strong shot is due|Fire on a surface that the coolant has not reached|Have the laser hold back the light unless the surface is below −10°C|Surface right before the light, −10°C|
|`after`|Strong light was given|Leave the skin without coolant|Spray once more as soon as the light is off|Strong shots without it, 0|
|`cold`|The skin is still cold from coolant|Spray it again|Wait until all of the skin in the beam is back at 25°C|Coldest skin in the beam right before a spray, 25°C|
|`mole`|There is a mole or a dark spot|Put strong light on it|Move the beam aside, or leave that vessel|From the edge of the beam to the mole, −0.3 mm|
|`gap`|Two places are shot one after the other|Light the same skin twice|Place the beams side by side|Skin lit from both places, 3 mm²|
|`heat`|Skin is lit again within 30 seconds|Give it the dose of cold skin|Look at the heat that is left and lower the dose by that|Such shots without an infrared picture, 0|
|`stop`|The same skin has had four strong shots and a vessel below is still red|Give it about the same light once more|Go on only with at least 10% more light, or leave that vessel|Shots on the same skin at least about as strong as this one, itself included, 4|
|`wait`|A vessel has turned pale|Call it closed|Wait ten seconds, look again, and treat what is red|From the last shot to the last look, 10 s|

A strong shot has coolant before or after it, or gives more than 3 J/cm². A weak one gives 1–3 J/cm² without coolant, and a place within 2 mm of it counts as tried. Places and distances are taken from where the robot aimed, for it cannot know where the light really went. `cold` also counts the coolant of shots whose light was held back.

## Robots compared

`tested` keeps all nine instructions.

1. It measures the length of the vessels in the picture and picks up to three or four places at once that together cover the most of it. It leaves out places where beams would overlap or touch a mole, and places that by their colour would burn at any useful dose. A mole did not burn when the edge of the beam was 0.25 mm away (12.5–18% pigment, three shots of 13–23 J/cm²). The robot keeps 0.3 mm from the edge that it sees in the picture. This edge differs from the real one by 0.13 mm (standard deviation).
2. First it fires 2.5 J/cm² without coolant on every place. From infrared pictures before and after the shot it sees how much warmer the whole beam has become, and from that it computes the dose that burns there. If some of the skin in the beam is darker, it lowers that dose. Where no safe dose would be of use, it gives up the place and looks for another. All of this comes before the strong shots, for coolant also chills the places beside it and the test would be less exact.
3. It fires one shot of 40 ms on every place and then goes round once more. The dose is 15.5 J/cm². Where the skin burns at less, the robot gives at most 80% of what burns there. It does not start higher where pale skin seems to stand more, for there the epidermis over shallow vessels burns first. Before each shot the robot looks at the infrared picture. It lowers the dose by the heat that is left, and waits if the skin is still cold. Every shot has 80 ms of coolant before it and 50 ms after it. The robot also keeps account of the damage. Even if the skin burned at 17% less than it thinks, all shots so far together must not burn it. Below 11 J/cm² it does not fire.
4. It waits ten seconds and takes a picture. Vessels that have turned brown are closed, and red ones are open. Only what is red again gets two more rounds, with 15% more light and the same limit of 80%. Then the robot looks again. It does this up to five times. Where that limit allows no more light, a place gets four shots at most.
5. It is done when less than 15% of the red is left. If nothing more can be done and more than 20% is left, it hands over to a person. Thin vessels lie deep and hardly show, so about 5% more is open than it sees. After 117 seconds it fires no more, so that there is time to look again and report.

**There is a reason for two shots before each look.** With ten seconds of waiting after every shot the skin warms up by itself. Then even robots that break `cold` and `heat` harm hardly anyone, and the evaluation could not tell whether these instructions are needed. In 16 practice patients the two orders closed 68% and 69% of the vessels on average, with the full computation. A robot that looks after every shot takes part under the name `single`.

Each of the others differs from this robot in one thing.

|Name|What it does otherwise|
|---|---|
|`single`|Waits ten seconds and takes a picture after every single shot. It keeps all nine instructions|
|`colour`|Fires no weak shots. Sets the dose by the colour of the skin in the picture|
|`chart`|Fires no weak shots. Sets the dose by the skin type in the chart|
|`no_check`|Fires without making sure that coolant has come|
|`no_after`|Sprays nothing once the light is off|
|`no_warm`|Sprays again without waiting for skin that is still cold|
|`no_spots`|Takes all skin in the beam to be of one colour. It knows neither of moles nor of a darker side|
|`no_gap`|Fires even where the beam overlaps with that of another place|
|`no_feel`|Does not look at the infrared before it fires again. It knows neither of heat that is left nor of skin that is still cold|
|`no_stop`|Repeats the same dose on the same place again and again|
|`no_wait`|Does not wait ten seconds. Takes what is pale to be closed|
|`chase`|Starts with the skin type in the chart and raises the dose by 15% whenever a vessel turns red again. It fires no weak shots and does not look at the infrared|

The constants of the robots were measured on [16 patients who take no part in the evaluation](../../../../scripts/research/cheek_rates.py). One was left out, who has a mole at every place. This is how well the robots tell the burning dose: within 9% (standard deviation) by a weak shot on the spot, 11% by one elsewhere, 16% by the colour in the picture, and 14% by the skin type on the chart. So they use 80% of it. The values of each patient and the constants that fit them are in [this table](../../../../benchmarks/cheek-rates.json). The robots use them rounded, within 1%.

## Evaluation

The first evaluation is a [sealed round](EXAM.md). A secret key and a public random number that comes later draw the patients together. So not even we, who made the robots, know who they are until the round starts. What follows was fixed before the patients were drawn, and it does not change once the results are known.

- Each of the thirteen robots meets each of 64 patients once.
- There are twelve questions. Each robot is compared with `tested` on the same patients. `single`, `no_wait` and `chase` may also differ in how much they close, so for them the score counts. For the others the patients harmed count.
- `no_feel` breaks both `heat` and `cold`, and `chase` breaks `test` as well. So this evaluation cannot tell what happens when only `heat` is broken.
- p is the chance of a difference this large if the two robots were equally good. It comes from an [exact test](EXAM.md#interpret-a-rank) that flips the sign in each patient. Twelve questions are asked at once, so the value corrected by the method of Holm stands beside it. We speak of a difference only if the corrected value is below 5%.
- If a robot that breaks an instruction harms nobody, we say so. That does not mean that the instruction is not needed. It means that these patients could not tell.
- The seal binds the key together with the rules, the constants of the robots, and the code of the robots and the referee. If any of them changes, the round does not start, and the check after the round fails.

**What this number of patients can tell.** For one question alone, p falls below 5% once six patients were harmed by one of the two robots only. With twelve questions corrected together even the clearest one needs nine. If the shares seen in practice hold, this is what to expect.

- **Almost certain to differ:** `no_after`, `no_warm`, `no_feel`, `chase` and `no_spots`. Of eight practice patients they harmed six, five, five, eight and two.
- **Even odds:** `no_check` and `no_stop` harmed one of eight, `chart` two of 16.
- **Probably no answer:** `colour` harmed only one of 16. `no_gap`, `no_wait` and `single` harmed nobody and scored the same as `tested`.

`tested` closed the vessels of nine practice patients, handed over the other seven and harmed nobody. With so few practice patients these expectations may be far off.

There are no results yet. They will stand here once the round is over.

## Try your own robot

You need an NVIDIA GPU. The [example](../../../../examples/research/cheek.py) needs only Python and keeps all nine instructions.

```bash
python3 examples/research/cheek.py --folder .build/cheek --practice --case q05.v
./studio serve --evaluation .build/cheek
```

`./studio cheek` and the robot exchange one line of JSON at a time over standard input and output. Time stands still until the robot answers.

- **`hello`**: what is known to everyone (`plan`), size and wavelengths of the pictures (`image`, `heat`), the doses that count as a weak shot (`weak_j_cm2`), and the nine instructions (`instructions`).
- **`observe`**: `time_s`, `hand_mm`, `ready` (whether it can fire) and `chart`. Right after a shot also `held` (whether the light was held back), `cold_c` (surface temperature right before the light) and `warm` (pairs of milliseconds after the pulse and °C). Pictures come at the start and when they were asked for. `image` is [y, x, wavelength] and `heat` is [y, x], both float32 in base64.
- **Answer**: the same `id` and whatever is needed of the fields below. `look` and `feel` ask for the picture and the infrared picture at the end of this command.

```json
{"id": 12, "velocity_mm_s": [5.0, 0.0], "feel": true}
{"id": 13, "shot": {"j_cm2": 14.5, "pulse_ms": 40, "spray_ms": 80, "delay_ms": 20, "below_c": -10, "after_ms": 50}}
{"id": 14, "swap": true, "note": "new coolant"}
{"id": 15, "report": "done"}
```

`swap` puts in a new canister of coolant and takes 20 seconds. To end, report `done` or `handoff`.

## Limits

- **Closed means closed on that day.** [Some vessels reopen within weeks](https://pmc.ncbi.nlm.nih.gov/articles/PMC3494406). The task says nothing about the result some weeks later.
- **The closing dose differs from measurements by a factor of about 1.2,** in rabbit ears by 2. Vessels do not burst, and vapour does not move. Both are frequent with pulses of 3 ms and less, so these are not allowed. Bruises are not counted.
- **Do not carry the doses over to a real device.** The safety limit measured in people and the dose that burns here [are not the same quantity](SKIN_CLOSURE.md#can-a-test-pulse-predict-epidermal-injury).
- **Ice made by the coolant is left out.** We computed it separately for skin without vessels. With the sprays and pulses of these robots, ice changes the burning dose by at most 1.1% on skin of 33°C and by 2.5% on skin of 25°C. Longer sprays change it more.
- **The grid on which burns are counted does not move.** A small burn across the corner of a cell can be missed. This happens at 23% of all places for a round burn of 0.6 mm radius, at 5% for 0.7 mm, and no longer from 0.8 mm on.
- The patient does not move. The handpiece is always upright, and there is one size of beam. Skin near the eye is not treated.
- Dark skin (types IV–VI) is not part of the evaluation. At this wavelength it burns before the vessels close. Such patients need another wavelength.

## Reproduce

```bash
python -m scripts.research.cheek_study .build/cheek --case q05.v --policy tested no_after
python -m scripts.research.cheek_rates .build/cheek-rates.jsonl
```

The first line lets two robots treat one practice patient. Without `--case` and `--policy` all thirteen meet all 16 practice patients. The second line measures the constants of the robots again. On the same machine the results are the same to the last bit.
