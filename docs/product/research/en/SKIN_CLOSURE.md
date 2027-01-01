# What does damage around the vessel wall predict?

[한국어](../SKIN_CLOSURE.md) · [Run a pulse](SKIN_LIGHT.md) · [Thermal model](SKIN_PHASE.md) · [Validation](SKIN_VALIDATION.md)

**The benchmark uses injury at 8 or more of 16 directions around the wall (Ω ≥ 1), measured 90 ms after the pulse ends, as a proxy for flow arrest.** This was the closest of six candidates across three experiments. On average, the threshold was 17% high in mice (8% high at 120 µm alone) and 7% low in hamsters. In rabbit ears it was 1.99 times even the nearest fluence compatible with the observations. **For pulses of 1.5 ms or less, this model cannot establish a closure threshold.** It cannot establish flow in an individual vessel or select treatment settings for people.

We kept the 100°C phase change model. With the original 16-site threshold, including latent heat reduced the root mean square error for six hamster vessel groups from 5.27 to 1.90 J/cm². For coagulation thickness in a glass cell, the error increased from 41.85 to 57.87 µm. None of the experiments below was used to fit coefficients.

## The original 16-site comparison at 532 nm

The original calculation used the 16-site threshold at +20 ms. In uncooled hamster skin windows at 532 nm and 10 ms, the computed threshold differed from the measured dose for a 50% probability of permanent damage by −5% to +11% in arterioles and +14% to +40% in venules. The calculation underestimated risk in small venules. It cannot establish that flow has stopped in a particular vessel or select an exposure for human facial skin.

We read the uncooled curves in [Vargas et al. (1999), p. 185 and figure 12](https://escholarship.org/uc/item/4wm4h21b) to about 0.1 J/cm². [Barton et al., abstract](https://pubmed.ncbi.nlm.nih.gov/10628303/) report about 250 exposures. We took the midpoint of each diameter bin as the lumen diameter. ED50 is the measured incident fluence associated with permanent injury in half the observations. The original threshold was the first fluence at which **the minimum Ω around a ring reaches 1**. All fluences are in J/cm². The direction count and signed difference refer to the primary calculation in connective tissue with boiling at 100°C.

|Vessel and lumen µm|Measured ED50|Connective tissue, 100°C|Difference|Directions at ED50 / 16|Connective tissue, boiling off|Fat, 100°C|
|---|---:|---:|---:|---:|---:|---:|
|Venule 65|7.4|10.36|+40%|0|4.09|3.77|
|Venule 95|8.4|11.48|+37%|5|4.30|4.18|
|Venule 125|9.6|10.94|+14%|9|4.92|5.32|
|Arteriole 35|9.5|10.59|+11%|0|5.30|4.69|
|Arteriole 65|10.4|10.14|−3%|16|3.98|3.68|
|Arteriole 95|11.9|11.32|−5%|16|4.25|4.12|

Vargas describes a thin connective layer covering the vessels from the subdermal side. We assigned it the thermal properties of dermis. Holding absorbed light fixed and changing only the surrounding tissue's conductivity, heat capacity and water content to those of fat **lowered the 95 µm venule threshold by a factor of 2.7**, from 11.48 to 4.18 J/cm². Do not transfer a dermal threshold to a vessel surrounded by fat.

* **Geometry.** Following [measurements of a similar window](https://escholarship.org/content/qt3f733071/qt3f733071.pdf#page=9), we put the vessel axis 90 µm below the exposed subdermal surface and 450 µm from the opposite surface. The optical layers from the incident side were 180 µm of fat-like tissue, 290 µm of dermis and 70 µm of epidermis. We assumed fat-like optics for the connective tissue, 10 µm walls, 4% melanin, venous and arterial saturations of 0.47 and 0.85, and 33°C initially. We omitted flow and the window glass.
* **Calculation.** We tracked 2²⁴ photons in a 3 mm beam and averaged absorption along the central 1 mm of the vessel. On a 2.5 µm cross-section we interpolated temperature at 16 mid-wall sites and integrated the [arterial wall rate](SKIN_VALIDATION.md) through the 10 ms pulse and 20 ms of cooling. Bisection narrowed the fluence bracket to 0.01 J/cm² without reference to the observed values.
* **When to stop integrating.** For the 95 µm venule, the thresholds at 10, 30, 45 and 90 ms after light onset were 17.52, 11.48, 10.63 and 10.06 J/cm². Heat continued to reach the wall after emission ended. At 30 ms the 5, 2.5 and 1.25 µm meshes gave 12.47, 11.48 and 11.11. A different seed gave 11.50. Starting at 29°C, a temperature reported at one site, gave 12.55.
* **Range of validity.** Without boiling, calculated blood temperatures at ED50 reached 227–425°C. Even with boiling, at the upper end of the primary threshold brackets, cells spanning 33–100% of the lumen volume exhausted their water at some point. Post-drying material changes, vapour motion, rupture and clot formation are unresolved.
* **Independent heat calculation.** Two solvers shared the same optical field, which yielded 1.64–2.41 times the incident fluence near the top of the lumen without an added multiplier. With matched 30°C initial conditions, roughly 30 µm of cover, 5 or 10 µm walls, saturations of 0.65 or 0.95, a 5 µm mesh and 45 ms of integration, their [six threshold pairs](../../../../benchmarks/skin-closure.json) agreed within 1.1% with boiling enabled or disabled. Both used 0.53 W/(m·K), 4.32 MJ/(m³·K) and 836.85 kg/m³ of water throughout. This checks heat transfer only.

Even flow arrest immediately after exposure does not settle the longer-term outcome. In a different experiment using simultaneous 532 and 1064 nm irradiation, [Choi et al. (2008), figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3494406/#F1) show flow returning close to baseline at three sites during 21 days of follow-up.

## Six endpoints compared with loss of flow

**Two observations at 595 nm.** [Li et al. (2014), tables 2 and 4](https://escholarship.org/uc/item/84z35897) removed the glass above a mouse dorsal skin window and illuminated the dermal side with a 5 mm beam without cooling. Flow stopped immediately in 21 of 32 vessels. **Fifteen of the 21 bled.** One constricted completely and five showed surrounding collagen damage. Only these 21 were followed for reopening. None reopened within an hour. Four transient coagulations and seven decreases in diameter left flow intact.

We fit an increasing logistic response to [the counts at each fluence](https://pmc.ncbi.nlm.nih.gov/articles/PMC4356526/#T2) for each pulse length. At 6 ms, ED50 was 10 J/cm² with a 95% profile likelihood interval of 8.46–10.24 J/cm². Only the 10 J/cm² group had mixed outcomes, so we used the limiting fit as the slope tends to infinity. **At 20 and 40 ms, both ends of the interval are unbounded.** A constant 50% response remains in the likelihood set. The nominal estimates of 10.67 and 10.73 J/cm² carry substantial uncertainty. The approximation treats vessels as independent. The [record](../../../../benchmarks/skin-flow.json) also includes exact binomial intervals at each dose.

[Aung et al. (2026), section 3.2](https://doi.org/10.3389/fmed.2026.1917018) used laser speckle imaging after one pass of 7 mm spots with 20% overlap on white rabbit ears. At 1.5 ms there was no clear immediate change at 5.5 J/cm². At 8 and 13 both main and branch vessels lost detectable perfusion through day 7. At 0.45 ms, all three fluences (4, 5.5 and 8) eliminated the immediate branch signal but partly preserved the main vessel signal. At 5.5 and 8, inhibition at day 14 was 30 ± 21% and 36 ± 7% respectively. These percentages describe reductions in perfusion.

**Reading the table.** At 90 ms after the end of each pulse, we divided each simulated threshold by the estimated ED50 in mice and hamsters. Rabbit imaging provides only bounds on signal loss. We used (5.5, 8] J/cm² at 1.5 ms and ≤4 for branches or >8 for main vessels at 0.45 ms. Inside a compatible interval we assigned a ratio of 1. Outside it we divided by the nearest boundary. Rabbit errors are therefore lower bounds. Cells show the **geometric mean ratio ×/÷ geometric standard deviation**. Multiplying or dividing moves one standard deviation on the natural log scale. The spread describes variation across simulated conditions.

|First endpoint reached|Mouse 595 nm (24 conditions)|Rabbit 595 nm (36)|Hamster 532 nm (6)|
|---|---:|---:|---:|
|1 wall site|0.86 ×/÷ 1.55|1.78 ×/÷ 1.66|0.65 ×/÷ 1.52|
|8 wall sites|1.17 ×/÷ 1.17|1.99 ×/÷ 1.67|0.93 ×/÷ 1.22|
|12 wall sites|1.27 ×/÷ 1.13|2.18 ×/÷ 1.73|1.03 ×/÷ 1.17|
|16 wall sites|1.29 ×/÷ 1.13|2.26 ×/÷ 1.75|1.06 ×/÷ 1.17|
|First lumen cell at 100°C|0.39 ×/÷ 1.43|0.55 ×/÷ 1.49|0.24 ×/÷ 1.26|
|Boiling in 50% of lumen volume|0.59 ×/÷ 1.50|0.68 ×/÷ 1.39|0.37 ×/÷ 1.32|

We counted sites with Ω ≥ 1 at mid-wall. They need not be adjacent. Boiling counts any lumen cell that used latent heat at least once, even if different cells boiled at different times. We averaged squared log ratios within each experiment, gave the three experiments equal weight and took the square root. For 8 sites the log RMS was 0.610 at +20 ms and **0.526** at +90 ms. The differences from 12 and 16 sites at +90 ms (0.579 and 0.602) were small. Restricting the mouse data to 6 ms, the only finite interval, still gave the smallest error for 8 sites (0.535). We used all three studies to select the endpoint. Independent validation is still needed.

**Where this fails.** For a 120 µm mouse lumen at 20 ms with axis depths of 90 and 150 µm, 8 sites required 10.76 and 11.72 J/cm². All 16 required 12.27 and 12.84. In rabbit branches the perfusion signal disappeared at 4 J/cm² with 0.45 ms pulses. The 8-site threshold was 13.54–20.79. Bubble-driven rupture or thrombosis could stop flow before the wall heats sufficiently. The model omits both mechanisms and heat transport by blood flow.

In the [792 threshold records](../../../../benchmarks/skin-flow.csv), `dry_volume_percent` is the percentage of lumen volume that ever exhausted its water at the first tested fluence above the threshold. At +90 ms, at least half of the lumen had run dry in 10 of 66 conditions for 8 sites and in 17 for 16 sites. One 16-site case reached 100%. Thresholds at this extreme are particularly uncertain because the model continues to conduct heat through an unchanged geometry after water runs out.

**Calculation.** We kept the optical and thermal coefficients fixed. We tracked 2²⁴ photons per geometry, averaged deposition over the central millimetre of a straight vessel and solved heat conduction on an insulated transverse section with 2.5 µm square cells. We assumed no axial heat loss. We interpolated temperature at the midpoint of the 10 µm wall before integrating Ω. Water boils at 100°C. All six 532 nm cases repeated the connective tissue setup above. Their 16-site brackets at +20 ms overlapped the original brackets.

For both 595 nm preparations we used one isolated pulse, 30°C initially, lumen oxygen saturation 0.85 and a total thickness of 1 mm. The mouse dermis had no overlying epidermis. We assumed lumens of 60, 90, 120 and 160 µm at axis depths of 90 and 150 µm. The shallowest 160 µm vessel touches the surface. For rabbits we used branch lumens of 90, 105 and 120 µm and main lumens of 150, 225 and 300 µm, each at assumed depths of 200, 300 and 500 µm. We used a 17.5 µm unpigmented epidermis based on [16–18 µm reported for rabbit pinnae](https://pmc.ncbi.nlm.nih.gov/articles/PMC8544166/), with dermis beneath it. Cooling was unreported. We omitted cooling and spot overlap.

## Whole blood in a glass cell

We compared predicted thickness with optical coherence tomography (OCT) in [Pfefer et al. (1999), figure 5](https://escholarship.org/content/qt4sw1826j/qt4sw1826j.pdf#page=8). At 532 nm and 10 ms, both versions underestimated thickness at all seven exposures.

|Fluence J/cm²|Spot mm|OCT µm|100°C µm|Boiling off µm|
|---:|---:|---:|---:|---:|
|4.4|5|57|37.5|37.5|
|5|5|88|52.5|57.5|
|6|5|100|65.0|75.0|
|7|4|112|72.5|87.5|
|8|3|145|80.0|97.5|
|9|3|172|85.0|107.5|
|10|3|175|90.0|117.5|

Venous blood from one donor filled a 2 mm optical path. We deducted 4.3% specular loss once at normal incidence and assumed 0.5 mm glass, 22°C and oxygen saturation 0.47. We averaged 3D absorption over the central 1 mm² and solved one-dimensional heat transfer at 2.5 µm spacing. Preventing heat loss into glass gave thicknesses of 50–90 µm with boiling and 62.5–130 µm without it.

We summed blood cell depths with Ω ≥ 1 after a 10 ms pulse and 20 ms of cooling, excluding any unaffected gap under the glass. Using the paper's haemoglobin kinetics instead of the arterial rate gave errors of 61.54 and 45.55 µm. The model omits changes in OCT brightness and shrinkage of the coagulum.

For thermography the top was open, incidence was 22° and reflection was about 2%. At 12 J/cm² the graph shows roughly 147°C and the text reports about 145°C. The simulated top cell reached 100°C with boiling and 363°C without it. A camera weights several depths. Neither prediction explains the measurement.

## Can a test pulse predict epidermal injury?

**The published K sets a safety limit. The simulated `K*` uses the fluence at which half the epidermal volume meets the model's damage criterion.** With a published approximation for infrared sampling depth, `K*` was about 1.5–2 times K. The data cannot separate the safety margin, variation among people and sites, and differences in injury definitions. **Do not transfer coefficients learned here to a real device.**

[Verkruysse et al. (2007), equation 6 and table 4](https://doi.org/10.1002/lsm.20581) examined 403 arm and lower-leg sites in 13 participants with skin types I–IV. The uncooled test pulse was 755 nm, 3 ms, 6 J/cm², using an 18 mm beam through an 8 mm aperture. A 1 kHz camera recorded the central 3 × 3.5 mm temperature rise ΔT **20 ms after the pulse ended**. The subsequent comparison exposures used 8 or 12 mm spots, 50 ms of spray and 30 ms of delay.

Seven readers graded crusting and erythema in photographs **24 hours later**. The authors limited the share of **all exposed sites** with unacceptable injury despite exposure below the predicted limit (category 3) to about 3%. This gave K = 36°C at 8 mm and 27°C at 12 mm. For crusting with a 2% limit, the corresponding values were 35 and 26°C.

### Why the paper cannot give a median injury threshold

Among sites above the predicted limit, table 5 reports unacceptable crusting at 66/116 sites for 8 mm and 37/106 for 12 mm. It pools all amounts above the limit. Figure 7a–b marks prediction categories and 7c–d shows mean injury scores. They do not supply injury counts and denominators by both spot diameter and exposure multiple. We therefore cannot identify the multiple at which half the sites were injured.

For each simulated exposure we started from a fresh state and integrated through 100 ms after the pulse. We found H where the median of the affected epidermal volume fractions in four central 1 mm² tiles reached 0.5. We then computed `K* = ΔT × H / 6`. The [record](../../../../benchmarks/skin-radiometry.json) stores H as `half_epidermis_j_cm2` and the 15 µm coefficient as `k_star_c`.

|Melanin|Test ΔT °C, 15 / 45.5 µm|Tiles affected by test alone / 256|H J/cm², 8 / 12 mm|K* °C at 15 µm, 8 / 12 mm|K* °C at 45.5 µm, 8 / 12 mm|
|---|---:|---:|---:|---:|---:|
|2.0%|13.69 / 11.64|0|28.98 / 28.38|66.1 / 64.8|56.2 / 55.0|
|4.0%|23.41 / 19.66|0|16.82 / 16.50|65.6 / 64.4|55.1 / 54.1|
|17.2% (separate)|62.75 / 51.87|52|6.32 / 6.23|66.1 / 65.2|54.7 / 53.9|

* **Spot diameter.** The published K fell 25% from 8 to 12 mm. For the two profiles without injury from the test pulse, `K*` fell only 1.9–2.1%. The model missed the size of this effect.
* **Sampling depth.** The reported 3–5 µm is the camera's wavelength band. Its effective sampling depth is unknown. We evaluated our usual 15 µm exponential weight and a 45.5 µm estimate from [Majaron et al. (2002), section 2.2 and figure 7](https://doi.org/10.1088/0031-9155/47/11/307) using 22 mm⁻¹ for an InSb camera in that band. At 45.5 µm the ratios were 1.53–1.56 for 8 mm and 2.00–2.04 for 12 mm. The record also contains 20 ms readings timed from onset for comparison.
* **Test-pulse injury.** With 17.2% melanin, all epidermal volume in each central tile reached Ω ≥ 1 from the uncooled test alone. We excluded that case from the ratios. The simulated H can exceed 6 J/cm² because it includes cooling. These profiles come from [cheek reflectance](SKIN_VALIDATION.md), with no mapping to individual participants.
* **Geometry and materials.** The 16 mm square patch started at 31.4°C. Grid spacings were 20 µm laterally and 10 µm in depth. At 755 nm the [material tables](SKIN_VALIDATION.md#materials-and-assumptions) give oxygenated and deoxygenated blood absorption of 2.6 and 8.5 cm⁻¹ and fat absorption and reduced scattering of 0.4 and 14.3 cm⁻¹.

## Reproduce the comparisons

Run the [vessel and glass cell](../../../../scripts/research/skin_closure.py), [flow threshold](../../../../scripts/research/skin_flow.py) and [radiometry](../../../../scripts/research/skin_radiometry.py) comparisons in the Studio environment with CUDA. The flow command writes both JSON and CSV. The [likelihood and log ratios](../../../../scripts/research/skin_flow_stats.py) and the checks on the published files run on CPU.

```sh
. .studio-env/bin/activate
out=$(mktemp -d)
python -m scripts.research.skin_closure --output "$out/skin-closure.json"
python -m scripts.research.skin_flow --output "$out/skin-flow.json"
python -m scripts.research.skin_radiometry --output "$out/skin-radiometry.json"
python -m unittest discover -s tests -p 'test_research_skin_closure.py'
python -m unittest discover -s tests -p 'test_research_skin_flow.py'
```

The Vargas and Pfefer papers are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We read and rounded values from their graphs and added model results. The original figures and specimen images are excluded. We also counted events from Li et al. and summarized perfusion observations from Aung et al., cited above.
