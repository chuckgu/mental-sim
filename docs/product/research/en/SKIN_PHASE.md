# Boiling, residual vapour and visible changes

[한국어](../SKIN_PHASE.md) · [Run a pulse](SKIN_LIGHT.md) · [Validation](SKIN_VALIDATION.md) · [Vessel experiments](SKIN_CLOSURE.md)

**A bright patch does not establish how much blood boiled or whether the vessel closed.** In the reference exposure, 30.02% of the blood volume underwent some vaporisation. By the first observation at 0.1 s the vapour had condensed. Optical effects could persist, yet no segment had sampled wall damage reaching Ω ≥ 1 in all 16 directions.

## Same light, different wall temperatures

The [network experiment](../../../../benchmarks/skin-phase.json) reuses the same absorbed energy field in all four runs. It uses a uniform 10 mm beam at 595 nm, 6 J/cm² for 6 ms, with 30 ms of spray and a 20 ms delay. We followed cooling through 1 s after emission began.

Vapour mass in blood and total latent heat are instantaneous values at the end of emission. Peak temperatures and affected volumes cover the whole run. Wall volume uses cell centres. The last column counts segments with **at least one** mid-wall sample at Ω ≥ 1.

|Boiling assumption|Peak blood °C|Blood volume affected|Vapour µg|Latent J|Peak wall °C|Wall volume at Ω ≥ 1|Segments / 96|
|---|---:|---:|---:|---:|---:|---:|---:|
|Disabled|173.4|33.53% reached 100°C|0|0|122.2|0.6790%|13|
|100°C|100.0|30.02%|22.094|0.05613|95.5|0.0172%|3|
|120°C|120.0|7.92%|4.320|0.01145|110.9|0.1633%|10|
|140°C|140.0|1.27%|0.486|0.00115|120.8|0.5967%|13|

We retain 100°C as the default. This improved the agreement with [living vessels](SKIN_CLOSURE.md) and worsened the agreement with whole blood in a glass cell. At 120 and 140°C we changed only the onset temperature to test sensitivity. We have no independent estimate of nucleation pressure or temperature. No blood cell in the numerical grid exhausted its water in these three runs.

## Reading the water and heat budgets

Each thermal cell stores energy per unit volume as **C ΔT + L q**. C is volumetric heat capacity, L is latent heat per unit mass and q is the present vapour mass per unit volume. Energy from light, conduction and surface exchange first raises the temperature to the specified boiling point. Further heating increases q up to the available water density W. Only after all water is exhausted can the temperature rise again. Cooling reverses these steps. The solver uses temperature differences for conduction and leaves thermal properties unchanged after drying, an extrapolation. There is no vapour transport, ice, vessel rupture, flow or tissue deformation.

* We used L = 2,256,400 J/kg from [NISTIR 5078, table 1](https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir5078.pdf#page=11). The [blood water mass fraction measured in 97 people](https://pubmed.ncbi.nlm.nih.gov/8472379/) was 0.797. With a model density of 1,050 kg/m³ this gives W = 836.85 kg/m³.
* Using [layer water ranges reported by Schwarz, p. 18](https://mediatum.ub.tum.de/doc/1324031/1324031.pdf#page=36), we assumed 650, 700 and 100 kg/m³ for epidermis, dermis and fat. Vessel walls use the dermal value. For an added material, `Thermal(..., water_kg_m3=...)` defaults to zero water.
* The fine grid around vessels stays active until its vapour condenses. Mixed cells apportion vapour in proportion to available water. Summing the region masses and multiplying by L reproduced the total latent heat to within 5.1 × 10⁻¹⁰ J.
* `damage()["blood"]` follows `patch.segments` order. `fraction_at_boiling` is the fraction of volume that has ever held vapour. In the disabled control only, it records the fraction reaching 100°C. `vapor_mg` is current mass. `cell_peak_sum_mg` sums individual cell maxima, an upper bound on simultaneous mass. `fraction_dried` records the volume fraction that has ever exhausted its water.

For insulated blood initially at 33°C with a uniform 10¹¹ W/m³ source, the exact plateau at 100°C lasts LW divided by the heating rate, or 18.8827 ms. At 125, 500 and 2,000 steps the estimates were 18.9323, 18.8850 and 18.8850 ms, each within one step. The largest relative energy error was 1.02 × 10⁻⁵. The [CPU test](../../../../tests/test_research_skin_phase.py) also checks the plateau while half the latent heat leaves.

## Which event did the experiment measure?

We bracketed the first appearance of vapour in any lumen cell within 0.01 J/cm², following each pulse for one additional pulse duration. Entries below are the midpoints of these brackets. Measured and simulated columns use incident J/cm². The measurements were held out of fitting.

|Observed event and wavelength|Measured|First vapour, 100°C|120°C|140°C|
|---|---:|---:|---:|---:|
|Human purpura, 585 nm|3.3 ± 0.6|1.19–1.40|1.55–1.82|1.90–2.23|
|Oxygen bubbles in glass, 585 nm|8.7|2.77|3.48|4.20|
|Oxygen bubbles in glass, 595 nm|11.9|6.74|8.46|10.19|
|Oxygen bubbles in glass, 600 nm|9.4|11.15|14.01|16.87|

[Dierickx et al.](https://escholarship.org/uc/item/9tw2r4d6) observed purpura in five people. Biopsies in four gave mean diameters of 24, 29, 39 and 58 µm. We used 0.30 ms for pulses of about 0.25–0.36 ms and a vessel centre depth of 0.30 mm. With 1.31% blood in the dermis, first vapour appeared below the observed threshold. The model cannot predict purpura because it omits wall rupture and red cell leakage.

[Kimel et al., pp. 4–5](https://escholarship.org/content/qt4d896000/qt4d896000.pdf?t=piyjen#page=4) observed bubbles that persisted after cooling. Their volume, about 20% of the blood volume, was consistent with release of most of the oxygen bound to haemoglobin. **The difference between 11.9 and 6.74 J/cm² at 595 nm compares oxygen release with water vaporisation.** It cannot quantify a vapour prediction error. We averaged simulations of 100, 200 and 337 µm glass capillaries at 22°C with a 1.5 ms pulse. Even a 140°C boiling point did not reproduce the observed wavelength ordering. We hold absorption fixed during emission. Changes associated with methaemoglobin affect subsequent exposures.

### Screening by blood above the vessel

A higher background blood fraction reduces light reaching the target. We kept melanin at 4%, dermal oxygen saturation at 0.47 and vessel oxygen saturation at 0.85. Each of the four diameters has equal weight. The first pulse in a pair delivers 80% of the corresponding simulated single-pulse threshold. Times are onset separations. Both 0.30 ms heat sources act during overlap and use the same optical properties. The entries give **total incident J/cm²**.

|Observed purpura or modelled first vapour|One pulse|0.1 ms|1 ms|3 ms|10 ms|
|---|---:|---:|---:|---:|---:|
|Human purpura|3.30|3.90|4.80|5.30|5.50|
|1% dermal blood|1.17|1.23|1.65|1.88|2.01|
|1.31% dermal blood|1.26|1.33|1.78|2.03|2.17|
|2% dermal blood|1.46|1.54|2.06|2.34|2.50|
|5% dermal blood|2.27|2.41|3.22|3.61|3.84|
|10% dermal blood|3.70|3.93|5.19|5.76|6.06|

Longer delays required more energy in every case. The individual single-pulse thresholds ranged from 1.10 to 3.75 J/cm². We report the whole range because the lesion's background blood fraction was unknown. Overlap with the observed range does not establish a mechanism for purpura.

## What scatters light after condensation?

We assume that cells which ever held vapour retain spherical voids of radius 0.5 µm occupying 1% of their volume. Their abundance and lifetime were not measured. Only the next photograph or pulse sees this change.

The [Mie calculation](../../../../drillbench/skin/bubbles.py) uses indices 1 inside and 1.37 outside, zero absorption in the void and independent scattering. For radius r, volume fraction φ and efficiency Q, the added scattering coefficient is 3φQ/(4r). At 595 nm this gives Q = 2.2925, anisotropy g = 0.8930 and 343.9 cm⁻¹ of added scattering. We sample the unpolarised angular distribution and mix tissue and void scattering according to their coefficients. For four radii and eleven wavelengths, relative differences in Q and absolute differences in g against [miepython](https://miepython.readthedocs.io/en/stable/07_algorithm.html) 3.0.2 were below 10⁻¹². This checks the sphere optics only.

### Immediate whitening

[Norvang et al.](https://escholarship.org/uc/item/54d8m0g9) looked for whitening or a texture change immediately after a 694 nm pulse. We specified a separate proxy in advance, a rise in [CIE lightness](https://cie.co.at/eilv/157) of at least 3 after averaging diffuse reflectance over the central half of the beam diameter. The clinical observation has no established conversion to this proxy.

The [scan](../../../../scripts/research/skin_whitening.py) used an 8 mm square with a uniform 100 µm epidermis, melanin absorption of 360 or 770 m⁻¹, 0.6% dermal blood and no cooling. Each run started cold and used a 0.5 ms rectangular pulse. We rescaled a fixed absorption field from 8,388,608 photons and recomputed heating at 2.8 and at every even fluence from 4 through 50 J/cm². Paired images used ten wavelengths under D65, with 1,048,576 photons per wavelength. For three independent checks at the peak and final exposure, we changed both seeds and doubled the camera photon count.

**None of the four scans reached a lightness increase of 3.** Lightness did not increase monotonically. The measured thresholds describe sites and are repeated for the two simulated diameters. The peak column gives the fluence at the largest simulated change, in J/cm².

|Site and spot|Observed J/cm²|Peak J/cm²|Peak ΔL*|ΔL* at peak, three checks|
|---|---:|---:|---:|---:|
|Covered, 2 mm|41 (31–50)|28|1.73|1.97–2.03|
|Covered, 5 mm|41 (31–50)|22|1.77|1.75–1.82|
|Sun-exposed, 2 mm|21 (12–31)|14|1.50|1.83–1.91|
|Sun-exposed, 5 mm|21 (12–31)|12|1.56|1.53–1.56|

At the reported central values of 41 and 21 J/cm², we varied only residual scattering. These [changes in lightness](../../../../benchmarks/skin-whitening.json) use 4,194,304 photons per wavelength. The heat and vapour histories are identical across each row.

|Site and spot|No voids|0.5 µm, 1%|0.25 µm, 1%|1 µm, 1%|0.5 µm, 0.2%|0.5 µm, 5%|
|---|---:|---:|---:|---:|---:|---:|
|Covered, 2 mm|−0.06|1.91|3.04|0.91|0.35|8.97|
|Covered, 5 mm|−0.15|1.61|2.73|0.86|0.18|8.30|
|Sun-exposed, 2 mm|−0.15|1.67|2.87|0.77|0.20|9.63|
|Sun-exposed, 5 mm|−0.33|1.29|2.49|0.54|−0.05|9.03|

For the sun-exposed 5 mm case, cells with vaporisation occupied 1.9645 mm³ of epidermis and retained 0.190 mg of vapour. Increasing the assumed void fraction from 1% to 5% crossed the lightness threshold in every row without changing that row's heat history. We retained the original default. **Whitening alone cannot identify the amount of vaporisation or wall injury in this model.**

![Simulated sun-exposed patch before and immediately after a 5 mm, 21 J/cm² exposure with the default void assumption.](../images/skin-white.png)
