# Coolant: how well it protects the skin, and when it freezes it

[한국어](../SKIN_COLD.md) · [The liquid film](../../../../drillbench/skin/film.py) · [The body below](../../../../drillbench/skin/body.py) · [Against measurements](../../../../scripts/research/skin_film.py) · [Against people](../../../../scripts/research/skin_cold.py) · [Tests](../../../../tests/test_research_skin_film.py)

**The longer the spray, the less the skin burns. But sprays that follow each other on skin that is still
cold freeze it.** The engine therefore tracks how much liquid is left on every 0.1 mm of skin, and counts
both kinds of injury.

- **Protection.** Skin with 2% pigment stands 9.7 J/cm² of a 40 ms pulse. With 30 ms of coolant before the
  light it stands 17.1, and with 80 ms before and 50 ms after it 28.1.
- **Freezing.** One spray of up to 100 ms is safe on skin at 33°C. With 80 ms every 5 seconds, the fourth
  spray takes half of the epidermis below −20°C. With 80 ms every 20 seconds, the seventh does.
- **Unevenness.** The rim of a 7 mm beam gets 56% of what arrives in the middle. The rim is protected less,
  and the middle freezes first.
- **Where not to use it.** Do not use it for sprays of 200 ms or more. There is no ice in the model, and it
  finds far less protection than was measured in people.

## The film is an amount, not a time

Before, the film stayed for 0.2 seconds, however much was sprayed. In reality the film of a 10 ms spray is
gone almost at once, and that of a 200 ms spray stays. Now the amount M of liquid is kept as the heat that it
can still take up by boiling, in J/m².

- **Arriving**, while the spray is on: share(r) · P / (1 + M/M₀). Where liquid has already collected, more of
  it runs off.
- **Covered** is M/M₁ of the surface, at most all of it. That part gives its heat to the coolant, the rest to
  the air.
- **Leaving** is the heat taken from the skin, and a loss L to the air.
- **Away from the middle** only share(r) = 0.035 + 0.965 · exp(−(r / 4.5 mm)²) arrives, and nothing beyond
  11.5 mm.

|Constant|Value|
|---|---:|
|Supply P|730 kW/m²|
|Half of it runs off when this much has collected, M₀|23 kJ/m²|
|The least that covers without holes, M₁|6.5 kJ/m²|
|Loss to the air L|12 kW/m²|
|While spraying|13,800 W/(m²·K), −46.5°C|
|Afterwards|30,000 W/(m²·K), −32.4°C|

One set of constants was fitted to the first four measurements below. The fifth was left out of the fit. It
used another nozzle, and started from 20 and from 70°C.

|Measurement|What was measured|Root mean square difference|
|---|---|---:|
|[Plastic, 10–500 ms](https://escholarship.org/uc/item/3sq2336r)|Time below 0°C, 0.06–10.5 s|31%|
||Time until the film is gone, 0.03–2.15 s|37%|
|[Copper disc, about 100 ms](https://escholarship.org/uc/item/6985c359)|Heat taken, 55–62 kJ/m²|58.9 calculated|
|[0–8 mm from the middle, 60 ms](https://escholarship.org/uc/item/291668sd)|Surface temperature|5.7°C|
|[Excised human skin, between laser pulses](https://escholarship.org/uc/item/5xx336vj)|Temperature at 50 and 100 µm|4.3°C|
|**Not fitted:** [silver on epoxy, 40–110 ms](https://escholarship.org/uc/item/634538x5)|Time below 0°C, from 20°C|29%|
||Lowest temperature|9.9°C|

From 40 ms on, the film is gone within a quarter of the measured time. For 10 ms it stays almost twice as
long as measured. Many of the temperatures were read from figures. The [record](../../../../benchmarks/skin-film.json)
has every measured value beside the calculated one.

### On skin at 33°C

|Spray|Heat taken|Film gone after|Surface below 0°C for|At 70 µm, 20 ms later|
|---:|---:|---:|---:|---:|
|20 ms|12 kJ/m²|0.06 s|0.05 s|22°C|
|30 ms|18 kJ/m²|0.09 s|0.10 s|17°C|
|50 ms|27 kJ/m²|0.16 s|0.19 s|12°C|
|80 ms|39 kJ/m²|0.27 s|0.33 s|6°C|
|100 ms|45 kJ/m²|0.34 s|0.44 s|3°C|
|200 ms|72 kJ/m²|0.69 s|0.98 s|−6°C|

On plastic the same film lasts about three times as long, for skin sends its heat to the surface faster.
Times that were measured on plastic do not hold for skin.

## The body warms the skin again

The patch is 2 mm thick, and before, no heat crossed its bottom. That is right for a single shot. A treatment
goes on for minutes, and the coolant takes about as much heat as the light brings, or more. Now the fat goes
on down to 12 mm, and blood warms cold skin and cools warm skin.

- In each second, fresh blood replaces 0.23% of the heat of the dermis. This follows from the [blood flow
  measured in the cheek](https://pmc.ncbi.nlm.nih.gov/articles/PMC5688780), 12.9 mL/min in 100 g.
- For fat we use 0.05%. The [1.3 mL measured in the thigh](https://www.jstage.jst.go.jp/article/circj/78/6/78_CJ-13-1273/_article/-char/en)
  would be 0.035%. With 0.02%, the surface after eight sprays of 80 ms, one every 20 seconds, differs by
  0.1°C.
- At rest the body sends what the air takes. After 100 seconds of waiting the skin is still at 33°C.
- After one spray of 80 ms the surface is at 18°C one second later, at 26°C after 5 seconds and at 29°C
  after 20.

## What counts as frozen

**A cell of the epidermis that was once colder than −20°C is taken to be dead.** A square millimetre is frozen
when this is so for half of its epidermis.

The limit comes from a [culture of human skin cells](https://escholarship.org/uc/item/3sq2336r), which was
looked at seven days after one spray. The time below zero alone does not explain how deep the cells had died.
The lowest temperature does.

|Spray|Dead after seven days|Once colder than −20°C, calculated|
|---:|---|---:|
|40 ms|nothing|25%|
|80 ms|nothing|49%|
|100 ms|the upper half|56%|
|200 ms|the upper half|79%|
|500 ms|everything|100%|

The paper does not say how warm the culture was when it was sprayed. We assumed 25°C. From 20°C, 80 ms would
give 59%, and from 33°C 37%. So the limit may be off by a few degrees.

In [27 people](https://escholarship.org/uc/item/08x0z8c6), sprays of 10–80 ms on the arm left no lasting
injury. Here too, sprays of up to 80 ms do not freeze skin at 33°C.

### How warm must the skin be before a spray?

Share of a thin epidermis, 60 µm, that one spray takes below −20°C. Thin skin freezes more easily.

|Surface before|50 ms|80 ms|100 ms|200 ms|
|---:|---:|---:|---:|---:|
|33°C|21%|32%|39%|58%|
|25°C|29%|43%|48%|69%|
|20°C|35%|51%|54%|77%|
|15°C|44%|59%|62%|86%|
|10°C|55%|68%|72%|98%|

Above 25°C no spray of up to 100 ms reaches half of it. The instruction `cold` of the [task on facial
vessels](../../../../drillbench/face/cheek_rules.py) comes from here.

We also sprayed the same place again and again without light, and looked which spray reaches half of a 70 µm
epidermis. In brackets is the surface temperature right before that spray.

|Every|50 ms|80 ms|
|---:|---|---|
|1 s|the fifth (6°C)|the third (8°C)|
|5 s|45% after eight (12°C)|the fourth (17°C)|
|10 s|37% after eight (16°C)|the fifth (17°C)|
|20 s|31% after eight (20°C)|the seventh (17°C)|

With 30 ms it is 36% after eight sprays, even with one every second.

Light makes up for part of it. Of 15 J/cm² about half is absorbed, which brings 75 kJ/m². A spray of 80 ms
before and one of 50 ms after take about 65 kJ/m². So the cold builds up where the shots are weak, just
outside the beam, and where the sprays of two places overlap.

## Against what people stood

This is the middle of a beam on skin without vessels, one column of cells. We looked for the dose with which
half of a 70 µm epidermis reaches Ω ≥ 1. [Record](../../../../benchmarks/skin-cold.json)

**[A 2026 study of 15 people with rosacea](https://pmc.ncbi.nlm.nih.gov/articles/PMC13773088/)** used 595 nm,
7 mm, 30–40 ms and 12–14 J/cm², with 30 ms of coolant before the light and 10 ms after it. The skin types were
II and III. No adverse event was reported.

|Pigment|Skin type|No coolant|30 ms before|30 before, 10 after|80 before, 50 after|
|---:|---|---:|---:|---:|---:|
|1.0%|I|15.1|25.9|28.9|45.1|
|2.0%|II|9.7|17.1|18.6|28.1|
|3.0%|III|7.4|13.1|14.2|21.5|
|4.5%|IV|5.8|10.2|11.1|16.6|
|6.0%|IV|4.8|8.7|9.3|14.0|

Doses are in J/cm², for a pulse of 40 ms. Pigment and skin type are linked through the [reflectance of
cheeks](SKIN_VALIDATION.md). Up to 2.7% pigment, skin does not burn at 14 J/cm² even with coolant before the
light only. Type II and the lighter part of type III lie below that, which agrees with the study. The darkest
type III (3.6%) burns from 11.8 J/cm² on in the calculation. We do not know whether the study had such
patients.

**Trials with long sprays do not agree.** Here the light is 585 nm, 1.5 ms and 5 mm.

|Pigment|0 ms|40 ms|100 ms|200 ms|300 ms|
|---:|---:|---:|---:|---:|---:|
|2.0%|8.6|17.8|20.2|21.5|22.1|
|4.0%|5.6|11.5|12.9|13.7|14.2|
|17.2%|2.5|4.9|5.8|6.1|6.3|

- In [20 people](https://doi.org/10.1001/archderm.139.6.743), more than 200 ms protected skin types I–IV up
  to 30 J/cm². The calculation gives 22 for 2% pigment and 14 for 4%.
- In [skin taken after death](https://pubmed.ncbi.nlm.nih.gov/11074515/), 40–100 ms protected at 8–10 J/cm²,
  and 100–250 ms up to 30. The first agrees with 4% pigment (11.5–12.9), the second does not.
- In the 20 people, types V–VI were injured at 8 J/cm² even with 200 ms. In the calculation they burn from
  6 on.

Ice may explain this. After 200 ms half of the epidermis is below −20°C in the calculation too. Frozen skin
takes up much heat before it thaws, and so gets less hot. That heat is missing here. The task therefore allows
no spray longer than 100 ms.

## When the same place is shot again and again

What light does to the epidermis (Ω) adds up. On the skin of the last section we fired the shot of our robots,
40 ms with 80 ms of coolant before and 50 ms after it. The skin had gone back to 33°C before every shot. This
is the dose that burns half of the epidermis, compared with that of a single shot.

|Shots|1|2|3|4|5|6|8|
|---|---:|---:|---:|---:|---:|---:|---:|
|Burning dose|100%|96%|95%|93%|93%|92%|91%|

From 1% to 6% pigment these shares agree within 0.6 percentage points. Damage grows very steeply with
temperature, here about with the 20th power of the dose. So shooting again is like shooting a little stronger,
and that little can decide whether the skin burns.

## In your own code

`film` and `body` turn all of this on. Without them the engine gives the same bits as before.

```python
from drillbench.skin import Beam, Body, Film, Laser, Spray
from scripts.research.skin_fixture import large

skin = Laser(large(), wavelength_nm=595, device="cuda:0", seed=1, film=Film(), body=Body())
skin.fire(Beam(7, 12), pulse_ms=40, spray=Spray(duration_ms=80, delay_ms=20))
skin.spray(Spray(duration_ms=50, delay_ms=0))  # as soon as the light is off
skin.wait(10.0)
epidermis = skin.damage()["epidermis"]
print(epidermis.fraction_over_one.max(), epidermis.fraction_frozen.max())
```

For every square millimetre, `fraction_over_one` is the share of the epidermis that was cooked, and
`fraction_frozen` the share that was once colder than −20°C. `fraction_colder` is the same for −15°C and
−25°C, in this order on its last axis. `skin.coolant.covered()` is the share of the surface that liquid
covers now, and `frost_s()` the longest stay below 0°C. `skin.coolant.balance()` tells whether the heat that
came and went adds up. In this example it was off by 10⁻⁷ of it.

## What is missing

- **Ice.** Water in the skin takes up no heat of melting. From about 100 ms on, this can make the protection
  look smaller and the cold reach deeper than it does.
- **Humidity and frost.** Water from the air that freezes onto the film makes it last longer.
- **Liquid that flows sideways.** Every cell counts its own. The nozzle is upright, 35–40 mm above the skin.
- **Stronger blood flow after the light.** Real skin turns red after a shot and carries more blood. That
  would warm it sooner.
- **Pigment cells.** They may be more sensitive to cold than other cells of the epidermis. Whether the skin
  turns pale cannot be told from this limit.

## Reproduce

```bash
python -B -m scripts.research.skin_film --output /tmp/skin-film.json
python -B -m scripts.research.skin_cold --output /tmp/skin-cold.json
python -B -m unittest tests.test_research_skin_film
```

The first one and the tests run without a graphics card. The second needs one to follow the light.
