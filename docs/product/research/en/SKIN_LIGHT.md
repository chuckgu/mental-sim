# Simulating light and heat in skin

[한국어](../SKIN_LIGHT.md) · [Validation and reproduction](SKIN_VALIDATION.md) · [Boiling and reflectance](SKIN_PHASE.md) · [Vessel and skin experiments](SKIN_CLOSURE.md) · [Coolant](SKIN_COLD.md)

Use one `Laser` per synthetic patch. It carries heat, vapour and accumulated thermal damage from one exposure to the next. **Read the vessel wall around its circumference and measure the affected volume of the epidermis.** The closest proxy in [three animal studies](SKIN_CLOSURE.md) was Ω ≥ 1 at 8 or more of 16 wall sites 90 ms after the pulse ended. It cannot establish a closure threshold for pulses of 1.5 ms or less. The engine simulates temperature and colour, but cannot predict when flow will return or select settings for treating a person.

**Coolant lasts as long as its liquid, and can freeze the skin.** With `film=Film()` and `body=Body()` a `Laser` counts [the liquid that is left and the epidermis that froze](SKIN_COLD.md). The example and records on this page use the first version, in which the film always stays for 0.2 s.

## Try two overlapping exposures

Run this from the repository root with the [Studio environment](../../../../README.md#install) (`.studio-env/bin/python`) and a CUDA device. The example uses the [benchmark geometry](../../../../scripts/research/skin_fixture.py). All distances are in mm. The origin is the centre of the top surface, +z points into the skin and volumes use `[z, y, x]` order. **Pulse and spray inputs use ms. The simulation clock and `wait` use seconds.**

```python
from drillbench.skin import Beam, Laser, Spray
from scripts.research.skin_fixture import large

skin = Laser(large(), wavelength_nm=595, device="cuda:0", seed=96000)
beam = Beam(diameter_mm=10, fluence_j_cm2=6, center_mm=(0, 0))
shot = skin.fire(beam, pulse_ms=6, spray=Spray(duration_ms=30, delay_ms=20),
                 section=((-4, 0), (4, 0)))
skin.wait(0.1 - skin.time_s)
wall = skin.damage()["wall"].samples
thermal = skin.surface_c()
photo = skin.picture((460, 550, 630))
skin.wait(0.95)
print(shot.section.complete, shot.section.temperature_c.shape, wall.by_direction.shape)
second = skin.fire(Beam(10, 6, (1, 0)), 6, Spray())
print(shot.start_s, shot.stop_s, second.start_s, skin.balance())
```

Light enters from 0.050 to 0.056 s. The first observation at 0.100 s is 44 ms after the pulse. The section finishes at 0.150 s as the clock advances. Expect a complete section of shape `(26, 200, 401)` and a wall array of shape `(96, 16)`. The second spray starts at 1.050 s. On a GB10, omitting the section and all intermediate observations left both absorbed energy arrays and the final temperature, vapour and damage history bitwise identical. Only call `reset()` for an independent run.

### Inputs

* `Beam` takes fluence in J/cm² on a plane normal to the beam. Tilting by θ stretches the footprint by 1/cos θ along the tilt direction while preserving incident energy. Choose a supported wavelength per shot with `wavelength_nm`. [Optical coefficients](../../../../drillbench/skin/materials.py) use cm⁻¹.
* `Spray` advances through `start_ms`, `duration_ms` and `delay_ms` before emission. Give an absolute `center_mm` or allow the centre to move with the beam by `offset_mm` plus `lever_mm × tan θ` along the tilt. The default 30 mm lever is an assumption. A new spray replaces residual coolant only in its footprint. Other areas retain their own expiry times for up to 200 ms.
* `Patch` accepts scalars, maps or functions of `(x_mm, y_mm)` for `epidermis_mm` and `melanin`. The dermis takes up the thickness difference. The deepest 10 µm contains three times the pigment concentration of the rest of the epidermis, conserving its column average. Defaults are 0.04 melanin, 0.0131 dermal blood fraction, 0.47 dermal oxygen saturation and 0.85 vessel oxygen saturation. These are simulation inputs. See [which observations informed them](SKIN_VALIDATION.md).
* A `Vessel` follows a polyline. Its diameter measures the lumen. Walls extend beyond it and junctions contribute volume once. Add named layers with `Layer(name, thickness_mm, optical, thermal)` in `Patch.layers`. A patch supports up to two damage laws.

### Outputs

* `shot.light` records energy in J. `incident_map_j`, `specular_map_j`, `reflected_j` and `top_j` locate incident, specular, diffuse and total returning energy on pixels up to 50 µm wide. `outside_j` counts light that missed the patch before reflection. `dose_j` supplies heat. `epidermis_j` and `vessel_j` give regional totals. `fractions()` checks the optical balance. With a final fat layer, photons continue down to 8 mm. `deep_absorbed_j` is separate from `absorbed_j` in the 2 mm thermal domain.
* `shot.section` samples the requested line from light onset through 100 ms. It interpolates within existing steps at 1 ms intervals during the pulse, at the end of emission, then every 5 ms and at 100 ms. `temperature_c`, `omega` and `coldest_c`, the lowest temperature since the start, use `[time, depth, point]` with `times_ms`, `z_mm` and `xy_mm`. Advance time until `complete` before reading the full trace.
* `damage()` reports 1 mm² columns for skin layers and arc segments for vessels. Ω is the time integral of the local damage rate. Use `fraction_over_one >= 0.5` for the **fraction of epidermal volume in a tile with Ω ≥ 1**. `max_omega` is sensitive to a single cell. Empty regions have zero volume and NaN temperatures and fractions. `outside_phase` flags freezing or boiling. The model omits freezing mechanics.
* `damage()["wall"].samples` interpolates temperature on rings at the middle of the wall, at most 0.1 mm apart. Each ring has 16 points spaced by 22.5° from the shallow side. `omega` is indexed by ring and direction. `by_direction` gives the fraction of valid points reaching Ω ≥ 1 for each segment and direction. Points outside the sample or inside another lumen are excluded. **Check for NaN before aggregating.** The eight voxel sectors in `.sectors` are a mesh diagnostic. The [wall record](../../../../benchmarks/skin-wall.json) has 7,123 valid points on 480 rings.
* `damage()["blood"].fraction_at_boiling` counts volume that has ever vaporised. `vapor_mg` and `balance()["latent_j"]` measure vapour still present. [Phase change](SKIN_PHASE.md) starts at 100°C by default. `boiling_c=None` disables it. `bubbles=None` disables only the residual optical effect.
* `surface_c()` extrapolates across the top half cell using the heat flux. `surface_c(depth_um=15)` integrates an exponential weight exp(−z/d) within each cell. Both give °C on 0.1 mm pixels, here 160 × 160. Camera noise, lag and the spectral response of a coolant film are absent.
* `picture` returns diffuse spectral reflectance and `.rgb`. It uses a fresh camera seed independently of treatment. Pass the returned `.seed` explicitly to reproduce a frame. Reading a frame does not advance the simulation.

### Read a section and replace blood between pulses

The caller decides when and where to replace blood. [Li et al. (2014), Results](https://escholarship.org/content/qt84z35897/qt84z35897.pdf#page=7) reported disappearance of transient thrombi within 10 s in the 1,064 nm experiment. The engine has no automatic refill interval or [closure rule](SKIN_CLOSURE.md). This example selects the first vessel in the patch above.

```python
line = ((-2, 0), (2, 0))
before = skin.cut(line)
pieces = [vessel == 0 for vessel, start, end in skin.patch.segments]
skin.refill(pieces, blood_c=33.0)
after = skin.cut(line)
print(after.temperature_c.shape, after.omega.shape, skin.balance()["refill_j"])
```

* `cut(line)` samples the current temperature in °C, Ω and the lowest temperature since the start at the same `xy_mm` and `z_mm` as `fire(section=line)`. All three have axes `[depth, point along line]`. Reading leaves the clock, ongoing recordings and subsequent pulses unchanged.
* `refill` takes one boolean per entry in `patch.segments`. It replaces only selected lumens and clears their thermal damage, coagulation, vapour and residual bubble history. In a mixed cell, heat capacity and water content determine the blood's share. The wall and surrounding tissue retain their heat and history. `refill_j` accumulates sensible and latent energy carried out minus incoming energy, in J. It can be negative when warmer blood brings heat in.

In a [paired experiment](../../../../benchmarks/skin-refill.json) two 0.25 mm lumens at 0.30 mm depth shared a 595 nm, 5 mm, 6 ms pulse at 5 J/cm². We replaced only the left lumen after 1 s. With a fixed camera seed, its CIELAB redness a* went from 16.34 before exposure to 11.50 after exposure and 16.20 after refill. The right side went from 16.23 to 11.42 and 11.51. Its optical properties stayed unchanged during refill. Some photons returning there had crossed the left side.

With both lumens refilled at 33°C, wall temperature at the end of a second identical pulse averaged 70.32°C at a 1 s gap and 67.02°C at 10 s. A fresh patch reached 65.41°C. Replaying the second pulse's absorbed energy distribution on a fresh 33°C patch gave 65.40°C for both gaps. Residual tissue heat explains the increase in this control. Run the [comparison](../../../../scripts/research/skin_refill.py) with `python -m scripts.research.skin_refill --output /tmp/skin-refill.json`.

## Where to place the region of interest

**Leave at least 1.5 mm between a scored vessel and the side wall, and 2.5 mm for image measurements.** In an independent check at 595 nm, vessel absorption fell short by 8.7%, 2.5% and 1.0% at distances of 0.4, 0.9 and 1.4 mm. The red channel was 24% darker at 0.5 mm.

**Avoid dark pigment features 0.2 mm wide or narrower.** A 0.1 mm stripe of 20% pigment spanning two thermal cells raised the apparent injury threshold from 2.47 to 3.50 J/cm² at 6 ms and from 1.67 to 2.48 J/cm² at 1.5 ms. Even 0.2 mm stripes shifted it by 5–15%.

We compared a 16 mm patch with the central 16 mm of a 24 mm patch. Each [edge comparison](../../../../benchmarks/skin-edges.json) used four matched seeds. Errors sum absolute deviations in mean epidermal absorption over 60 boundary tiles and divide by their summed reference absorption.

|Beam centre x, tilt|Missed J|Open sides|Mirror sides|
|---|---:|---:|---:|
|0 mm, 0°|0.000|18.4%|31.3%|
|3 mm, 0°|0.000|4.0%|9.2%|
|5 mm, 0°|0.670|12.9%|1.8%|
|6.5 mm, 0°|1.471|14.0%|0.7%|
|6.5 mm, 20°|1.522|13.2%|3.8%|

Pooling the four footprints touching or crossing the edge gave 12.23% open and 2.95% mirrored. `Laser` uses `sides="mirror"` for photons travelling inside. Energy incident outside stays outside. Open sides were closer for the centred and just-touching beams. `Transport.shoot` defaults to open sides for comparisons with finite slabs.

## Time and repeatability

The branching network has 17 paths totalling 48 mm in a 16 × 16 × 2 mm patch. Centres lie 0.20–0.44 mm deep, lumens span 0.10–0.40 mm and walls are 10 µm thick. We used [measurements in 14 people](https://doi.org/10.1002/lsm.23280) to choose the scale of this synthetic geometry. The epidermis varies from 60 to 90 µm and includes a pigment boundary and spots.

[Timings](../../../../benchmarks/skin-benchmark.json) are synchronised wall times on one NVIDIA GB10 using Warp 1.13.0. Each run covers the interval from spray onset through 1 s after light onset. The uniform 595 nm beam spans 10 mm at 6 J/cm². We excluded 3.53 s for setup and 1.80 s for a warm-up with cached kernels. A second pulse starts with the first pulse's residual state and moves 1 mm laterally.

|Pulse|Runs|Mean s|P95 s|Within 2 s|Mean with readout s|Within 2 s with readout|
|---|---:|---:|---:|---:|---:|---:|
|6 ms, first|96|1.710|1.735|96/96|1.773|96/96|
|6 ms, second|12|1.943|1.991|11/12|2.007|6/12|
|1.5 ms, first|1|1.649|—|1/1|1.711|1/1|
|20 ms, first|1|1.797|—|1/1|1.863|1/1|

**All 96 first pulses met the 2 s target. One overlapping pulse took 2.031 s before readout.** Adding a damage readout pushed half the overlapping runs over 2 s. [An earlier run](../../../../benchmarks/skin-timing.json) under CPU contention also used a different interval for regrouping photons. We cannot attribute the speed difference to either change alone.

These are separate means over three runs with a device synchronisation at each stage. A 320 × 320 three-band image took another 1.52 s before exposure or 1.51 s at 0.1 s.

|6 ms pulse|Prepare and spray s|Light s|Heat during pulse s|Cooling s|Readout s|Total s|
|---|---:|---:|---:|---:|---:|---:|
|First|0.078|0.761|0.097|0.755|0.065|1.756|
|Second|0.081|1.017|0.097|0.752|0.061|2.007|

For each region we divided the sample standard deviation of absorbed energy by its mean over 96 independent first pulses (seeds 96000–96095). This measures **single-pulse variability**. We included regions outside the beam. Each run launched 6,291,456 packets and split outward paths while preserving their weight.

|Region|Count|Median|P95|Max|Over 2%|
|---|---:|---:|---:|---:|---:|
|Epidermis, 1 mm²|256|1.20%|1.55%|1.68%|0|
|Vessel, 0.5 mm|96|0.75%|1.27%|1.41%|0|

The same precision does not follow for a damage threshold. With 16 times as many photons, absorption went from 3.12154 to 3.12135 J, yet blood volume reaching boiling went from 30.02% to 30.43%. In the reference run 5.09% of the epidermis also reached 0°C or below.

## Resolution and conservation

The optical grid uses 20 × 20 × 10 µm cells. The [thermal solver](../../../../drillbench/skin/heat.py) keeps this spacing in one box around the vessels with a 50 µm margin. With `Resolution(sparse=True)`, which the task on facial vessels uses, it does so only in the cells within 50 µm of a vessel, 4–13% of the box in 16 practice patients. After the same six shots on one of them, the burnt share of the epidermis agreed with the whole box within 0.7 percentage points in every square millimetre, and the share of wall points with Ω ≥ 1 within 0.1. Single 0.1 mm pixels of the surface differed by up to 2.5°C two seconds after a shot. A shot took 2.6 times less time. Elsewhere it groups cells to 100 µm laterally and 10, 20 or 100 µm in depth. Heat transfers across each shared face with equal and opposite signs. Each time step is at most 0.94 times the smallest heat capacity divided by the corresponding sum of conductances. We integrate Ω at midpoint temperatures over at least ten steps per pulse.

We tested a curved 100 µm lumen under a 1 mm beam at 585 nm. Paired entries give 1.5 ms / 6 ms. A weak exposure tests temperature. A stronger one places some of the 320 wall sites across the damage threshold.

|Grid|Peak wall °C at 3 J/cm²|Sites with Ω ≥ 1 at 15 J/cm², out of 320|
|---|---:|---:|
|Uniform 10 µm|80.96 / 70.70|34 / 34|
|10 µm near vessels only|80.96 / 70.70|34 / 34|
|Coarsened through vessels|92.38 / 79.75|56 / 55|
|20 µm lateral, 10 µm deep|76.58 / 69.56|42 / 42|
|12.5 µm lateral, 10 µm deep|80.67 / 71.15|38 / 38|
|25 µm lateral, 10 µm deep|74.16 / 68.13|40 / 38|

Coarsening only away from vessels preserved the wall count at 10 µm. The timed grid crossed the threshold at eight additional sites for each pulse duration. [Changing alignment](../../../../benchmarks/skin-resolution.json) also matters. At 34 J/cm², four of six placements of a 0.4 mm vessel crossed Ω = 1 in all 16 directions. Two remained at 15 directions with 16 times as many photons. Counting voxel sectors instead can misestimate a 10 µm wall's volume by −42.1% to +27.3%.

Fine cells around vessels may merge 25 ms after emission ends, depth cells at 35 ms. Vapour delays merging. The top 60 µm retains spacing of 20 µm or finer. Compared with waiting 150 ms to merge, the 90% wall thresholds fell in the same 0.005 J/cm² brackets in six tests. A separate cooling test found maximum differences of 0.17°C at the surface and 0.53°C in the 15 µm channel against a 2.5 µm reference.

The reference pulse deposited 3.12154 J in the thermal grid and 0.21981 J below it. At 1.05 s the change in sensible heat was −0.95692 J. Latent heat was zero. Air, spray and residual coolant removed 0.00631, 0.63028 and 3.44188 J. Across 96 first and 12 overlapping pulses the maximum relative discrepancies were zero for light and 4.07 × 10⁻⁸ for heat. The sides and bottom are insulated. Long-term recovery with blood flow remains untested.

## What can a camera distinguish?

![Before and 100 ms after emission. A shallow vessel is on the left of each image and a deep vessel on the right.](../images/skin-light.png)

At 550 nm, contrast in this 6 mm patch was 31.8% at 0.235 mm depth and 2.9% at 0.50 mm. The shallow vessel's red channel dropped from 142.9 to 130.5. Holding blood and wall optics fixed gave 142.6. Both vessels lie 1.8 mm from a side, so this is a qualitative illustration.

![Synthetic vessel network before spray and 0.1 s later, 44 ms after light switched off.](../images/skin-network.png)

For the network, the [image comparison](../../../../benchmarks/skin-view.json) uses a reference averaging 16 runs of ten wavelengths at 8,388,608 photons each. Comparison frames share a budget of about 18.9 million photons across three or ten wavelengths. The first numeric column gives the mean absolute reference change in 8-bit sRGB. The rest give mean absolute errors in that change across all pixels and channels, including the edges.

|Pixel mm|Reference change|3 bands, fresh seed|3 bands, same seed|3 bands, paired|10 bands, paired|
|---|---:|---:|---:|---:|---:|
|0.05|0.56|13.09|12.58|0.83|0.69|
|0.10|0.55|6.58|6.21|0.62|0.37|
|0.20|0.54|3.45|3.18|0.56|0.23|
|0.40|0.54|1.91|1.73|0.55|0.15|

A fresh seed gives an error larger than the change at every scale above. For a controlled comparison only, an explicit shared seed with `paired=True` also shares extinction bounds. Unchanged paths then cancel much of the sampling noise. We used this mode for the illustrations and reference. `photo.integrated(8).rgb` collects more light per output pixel at the cost of fine detail. These tests measure Monte Carlo noise. A physical camera's noise and optics remain unmeasured.

[Reproduce the tests](SKIN_VALIDATION.md) · [Interpret the wall threshold](SKIN_CLOSURE.md)
