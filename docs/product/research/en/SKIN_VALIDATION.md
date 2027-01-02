# What has the skin model been checked against?

[한국어](../SKIN_VALIDATION.md) · [Run the model](SKIN_LIGHT.md) · [Boiling and whitening](SKIN_PHASE.md) · [Closure, coagulation and test pulses](SKIN_CLOSURE.md)

**Light transport and heat conduction passed numerical checks. A temperature history alone does not establish visible injury or vessel closure.** We used cheek reflectance to choose optical parameters. We held out arm reflectance, cooling, thermal injury and vessel observations. Some comparisons share inputs with their measurements, as noted below.

## Light transport

The surface uses Snell refraction and unpolarised Fresnel reflection. Inside the patch we assume a common refractive index of 1.37. Tissue scattering follows Henyey–Greenstein, with [Mie scattering from residual voids](SKIN_PHASE.md). The solver samples free paths using extinction bounds in two depth bands and null collisions. It tracks absorption, reflectance, transmission, lateral escape and energy that missed the patch. A path exceeding its calculation budget fails explicitly.

The [slab checks](../../../../benchmarks/skin-transport.json) used 1,048,576 photons in 32 batches. Both media have absorption 10 cm⁻¹ and scattering 90 cm⁻¹. We checked the reference values in the [MCML manual, section 6.1](https://omlc.org/software/mc/man_mcml.pdf#page=52) and [Prahl's dissertation, pp. 35 and 39](https://omlc.org/~prahl/pubs/pdf/prahl88.pdf#page=49). The van de Hulst slab is 0.02 cm thick, index matched, with g = 0.75. Giovanelli's half-space has n = 1.5 and g = 0.

|Quantity|Reference|Computed|Difference / standard error|
|---|---:|---:|---:|
|van de Hulst reflectance|0.09739|0.097248|−0.66|
|van de Hulst transmittance|0.66096|0.660975|+0.05|
|Giovanelli total reflectance|0.2600|0.260149|+0.44|

Giovanelli's value includes 0.04 specular and 0.220149 diffuse reflection in this run. Prahl's table identifies the reference as total reflectance. All three results fell within the predefined three standard errors.

We also ran the original programs below outside the repository. Each comparison used the same 1.6 mm sample, 10 µm grid and 100 µm depth bins. The error is the sum of absolute differences in absorbed energy divided by the reference total. We used 4,194,304 photons in our solver.

* [MCML 1.2, Wang, Jacques and Zheng](https://omlc.org/software/mc/mcml/mcml-src/index.html) used two million photons with n = 1.37 and a matched lower boundary. Layers were 60 µm upper epidermis, 10 µm basal epidermis, 1.2 mm dermis and 0.33 mm fat. The error was **0.157%**.
* [mcxyz, Jacques and Li, July 2019](https://omlc.org/software/mc/mcxyz/index.html) used 4,680,801 photons, a 1 mm beam, a 100 µm sinusoidal vessel and matched indices. The error was **0.360%**. Blood absorbed 7.390% and 7.370% of incident energy in the two calculations. We padded the external grid with one transparent cell and excluded it from scoring to limit truncation of negative fractional coordinates into the first cell.

The random generator advances a 32-bit PCG state with multiplier 747796405 and increment 2891336453. The output permutation supplies draws only. [Regression tests](../../../../tests/test_research_skin_controls.py) check escape from every state in ten short cycles of the former feedback scheme. A full state period does not establish independence across photons.

## Heat transfer and numerical uncertainty

The [conduction tests](../../../../benchmarks/skin-heat.json) refine the grid from 20 to 10 to 5 µm.

* Cool the surface of a 33°C half-space to 10°C and hold it there. At 50 ms, the temperature drop divided by 23°C equals `erfc(z/√(4αt))`. Maximum normalised errors were 0.0729%, 0.0180% and 0.0045%.
* Heat an infinite cylinder of radius a = 0.1 mm by 40°C. The fraction of the original excess temperature remaining at its centre equals `1 − exp(−a²/(4αt))`. Between 0.25 and 2 times the 29.40 ms half-life the corresponding errors were 0.442%, 0.110% and 0.0267%.

An independent comparison of version `216d3ca` before boiling found that thresholds for damage all around the wall averaged 1.0% higher than the reference, with individual differences of −2.7% to +5.9%. Half-volume epidermal thresholds averaged 0.9% lower, ranging from −1.8% to −0.3%. The comparison detected no systematic bias from splitting photon packets. **Treat a single segment within ±6% of its wall threshold and a single tile within ±2% of its epidermal threshold as unresolved.** These intervals describe numerical disagreement before phase change. They do not measure prediction error in people.

## Materials and assumptions

* **Blood.** [Tunnell et al. (2003), tables 1–2](https://coilab.caltech.edu/documents/26472/TunnellJ_2003_Appl_Opt_42_p1367.pdf#page=3) give absorption 191 cm⁻¹, scattering 467 cm⁻¹ and g = 0.99 at 585 nm. Absorption alone along a 100 µm central path gives transmittance 0.148 and a front-to-back absorption ratio of 2.60. A circular vessel at 85% oxygen saturation including scattering gave [ratios](../../../../benchmarks/skin-vessels.json) of 2.25, 2.23 and 2.24 at 10, 5 and 2.5 µm.
* **Oxygenation.** We used the difference between oxygenated and deoxygenated spectra in [Bosschaart et al., table 1](https://ris.utwente.nl/ws/files/107289103/Bosschaart2014_Article_ALiteratureReviewAndNovelTheor.pdf) for both dermal and vessel blood. At 75% saturation the 585 nm reference and the rounded 595 nm value of 66.2 cm⁻¹ are preserved. At 595 nm, 47% and 85% give 83.53 and 60.01 cm⁻¹. We approximated blood scattering with λ^(−1.7) following [Roggan et al.](https://doi.org/10.1117/1.429919).
* **Skin.** For wavelength λ in nm, [Salomatina's excised tissue measurements in Jacques (2013), table 1, rows 7 and 6](https://omlc.org/news/dec14/Jacques_PMB2013/Jacques_PMB2013.pdf#page=6) give reduced scattering 68.7(λ/500)^(−1.161) for epidermis and 45.3(λ/500)^(−1.292) cm⁻¹ for dermis. We divide by 1−g with g = 0.79. Walls use dermal scattering by assumption. Background absorption follows [Jacques](https://omlc.org/news/jan98/skinoptics.html) and fat optics follow [Shimojo et al., table 3](https://doi.org/10.1117/1.JBO.25.4.045002).
* **Heat.** The default starts at 33°C. For epidermis, dermis and blood we used the Tunnell model's volumetric heat capacity of 4.32 MJ/(m³·K) and conductivities of 0.26, 0.53 and 0.53 W/(m·K). Fat and vessel walls use [IT’IS 4.1](https://doi.org/10.13099/VIP21000-04-1) via the [material library](../../../../drillbench/studio/thermometry.py). During spray the boundary uses −50°C and 4,000 W/(m²·K), during the 200 ms residual film −26°C and 3,000, and in air 25°C and 10.
* **Vessel walls.** We retained A = 5.6 × 10⁶³ s⁻¹ and E = 430 kJ/mol from [Agah et al.](https://doi.org/10.1002/lsm.1900150205). This **extrapolates measurements on human arteries at 66–76°C for 15–1,500 s to small vessels and milliseconds**. We also use this rate for optical changes in blood. Fat has no damage law.

### Rapid heating of epidermis and dermis

[Simanovskii et al. (2006)](https://web.stanford.edu/~palanker/publications/pulsed%20hyperthermia.pdf) heated a fibroblast monolayer with a CO₂ laser for 0.3–100 ms. [Lukač et al. (2019), equation 4 and figure 5](https://doi.org/10.1007/s10103-018-02704-1) combined short and long exposures. Applying their rates to both epidermis and dermis is an assumption.

With T in kelvin, compute `kᵢ = Aᵢ exp(−Eᵢ/RT)` and `k = (k₁⁻ᵖ + k₂⁻ᵖ)^(−1/p)` at each time, then integrate `Ω = ∫ k dt`. We used p = 0.161 and (A, E) pairs (4.7 × 10⁸⁹ s⁻¹, 567 kJ/mol) and (1.45 × 10⁴ s⁻¹, 10.3 kJ/mol). The 2019 printed E₁ of 5.67 × 10⁷ J/kmol yields −143.9°C at 1 s, inconsistent with figure 5. [The authors' 2021 paper below equation 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC8518959/) specifies **5.67 × 10⁸ J/kmol**. We retained the 2019 p. The long-duration process alone gives 57.13°C at 1 s.

|Constant temperature for Ω = 1, °C|1.5 ms|3 ms|10 ms|40 ms|1 s|
|---|---:|---:|---:|---:|---:|
|Former bulk skin model|79.52|77.34|73.62|69.44|60.09|
|Two rates|133.63|97.68|81.56|73.13|62.07|

The former model used 1.8 × 10⁵¹ s⁻¹ and 327 kJ/mol. For the measured 1 ms pulse in figure 2 with a 121°C peak, we read the normalised curve through 8 ms. Starting at an assumed 20°C, Ω rose from 0.235 at light shutoff to **1.016** after cooling. At the engine's usual 33°C start it reached 1.316. The paper uses time spent above temperature levels. Our separate approximation to that method gave 0.740 at 20°C. We did not extrapolate the cooling tail. The [integrals](../../../../benchmarks/skin-shock.json) exclude the digitised points and source figure.

## Vessel and skin observations held out of fitting

### Damage and purpura

[Nelson et al. (1995)](https://escholarship.org/content/qt7xd3s9xk/qt7xd3s9xk.pdf) exposed 879 vessels in the chick chorioallantoic membrane at 585 nm. Each site received three exposures 30 s apart. For 50 µm vessels, the reported frequencies of damage at 3, 4, 5 and 6 J/cm² with a 0.45 ms pulse were 43%, 45%, 40% and 45%. Simulated lumen volumes showing vaporisation increased from 62% through 78% and 86% to 93%. The wall volume reaching Ω ≥ 1 stayed at zero. **Neither signal explained the observed frequencies.**

The short experimental pulse used a 5 mm spot. We illuminated the central 0.5 mm, started at 37°C and followed cooling for 20 ms. For a 10 ms, 0.5 mm exposure at 7 J/cm², the affected wall fractions for 50, 90 and 130 µm lumens were 0%, 0% and 1.16%. Tripling Ω while resetting temperature each time gave 0%, 2.90% and 14.0%. A spatial fraction in one vessel has a different denominator from the fraction of vessels injured. The model omits flow, wall rupture, bleeding and later changes.

[Dierickx et al. (1995)](https://escholarship.org/uc/item/9tw2r4d6) studied vascular lesions in five people with 585 nm, 5 mm beams at ±15°. We placed four biopsy-derived diameters at 0.30 mm depth and used 1.31% blood in the dermis. Pulse pairs start with 80% of the corresponding single-pulse threshold. At a separation of 0.1 ms the assumed 0.30 ms rectangular pulses overlap.

|Total J/cm²|One pulse|0.1 ms|1 ms|3 ms|10 ms|
|---|---:|---:|---:|---:|---:|
|Human purpura|3.30|3.90|4.80|5.30|5.50|
|First vapour|1.26|1.33|1.78|2.03|2.17|
|First wall cell at Ω ≥ 1, boiling off|2.47|2.52|3.21|3.71|4.10|

Both models gave low values. They reproduced the trend of increasing total exposure with delay. The wall control superposed temperature responses over 40 ms. [Background blood and boiling comparisons](SKIN_PHASE.md) cover the 1–10% sensitivity range and the separate experiment of [Kimel et al. (2005)](https://escholarship.org/content/qt4d896000/qt4d896000.pdf?t=piyjen#page=4), where persistent bubbles were attributed to oxygen release.

### Pigment change and whitening

[Norvang et al. (1997), table 1](https://escholarship.org/content/qt54d8m0g9/qt54d8m0g9.pdf#page=11) estimated melanin absorption from reflectance at 25 sites. We used 360 and 770 m⁻¹ at 694 nm in a 100 µm epidermis and scaled by 100/70 for a 70 µm layer to preserve optical thickness. We used 0.6% dermal blood and no cooling for the 0.5 ms exposure. We excluded predictions for skin that was never exposed.

The [epidermal calculation](../../../../benchmarks/skin-epidermis.json) integrates a pencil beam over a circular spot on uniform layers. At the centre we used 5 µm depth cells and neglected lateral heat flow. We recomputed evaporation and condensation for each fluence and integrated to 50 ms after emission. The primary criterion is Ω ≥ 1 through at least half the epidermal thickness. The last column shows the more sensitive first-cell criterion. All entries use J/cm².

|Site|Hyperpigmentation|Hypopigmentation|Immediate whitening|Model, half thickness|Model, first cell|
|---|---:|---:|---:|---:|---:|
|Covered|15 (8–23)|26 (23–27)|41 (31–50)|9.93–17.26|9.20–16.52|
|Sun-exposed|12 (6–26)|12 (8–26)|21 (12–31)|5.63–9.58|5.21–9.14|

The eight combinations per site cover 2 and 5 mm spots, two epidermal thicknesses and uniform or basal pigment. The model's half-thickness threshold fell inside the measured hyperpigmentation ranges in 8/8 and 7/8 combinations and inside the hypopigmentation ranges in 0/8 and 2/8. These counts describe parameter combinations. The simulation does not model pigment loss or production.

Before the optical update, the half-thickness ranges were 11.47–20.03 and 6.36–10.89 J/cm². The improved colour fit moved the predicted thresholds further below observed hypopigmentation. Disabling latent heat changed them by at most 0.022 J/cm². We assessed [immediate whitening](SKIN_PHASE.md) using reflected light.

### Cooling and alignment

The numbers here come from the first version, in which the film always stays for 0.2 s. [Coolant](SKIN_COLD.md) has those with a film that lasts as long as its liquid, and a comparison with a clinical study of 2026. For cooling comparisons we used the three cheek profiles below with a 10 ms delay and 5 mm diameter. They have no one-to-one correspondence with clinical skin types. The model reached −8.5°C and −18.0°C before emission after sprays of 100 and 300 ms. The omission of freezing limits absolute thresholds in these runs.

* [Tunnell et al. (2003)](https://doi.org/10.1001/archderm.139.6.743) studied abdominal skin in 20 people at 585 nm and 1.5 ms. With sprays over 200 ms the epidermis remained protected at 30 J/cm² in types I–IV, while types V–VI showed injury even at 8. From light to dark our thresholds were 8.69, 5.64 and 2.48 J/cm² without spray and 18.50, 12.17 and 5.22 after 300 ms. We underestimated protection in lighter skin.
* [Dai et al. (2003), abstract](https://doi.org/10.1002/lsm.10183) report no injury in excised type I–II skin up to 15 J/cm² at 595 nm, or 20 with cooling. Type VI showed damage at 4 with 100 ms of spray and a 40 ms pulse. At 40 ms our lightest profile gave 9.70 without spray and 20.35 with 100 ms. The darkest gave 6.25 with spray.
* [Tunnell et al. (2000), abstract](https://pubmed.ncbi.nlm.nih.gov/11074515/) describe postmortem histology in one donor. At 585 nm, 1.5 ms, sprays of 40–100 ms protected the epidermis at 8–10 J/cm². Longer sprays raised the threshold to as much as 30. Our middle profile gave 9.25, 10.24 and 11.55 after 50, 100 and 200 ms. Initial temperature and pigment concentration were unavailable in the abstract.

We assumed a wetted area growing linearly to 23 mm diameter at 70 ms for a 0.8 mm nozzle, based on [Aguilar et al. (2001)](https://intra.ece.ucr.edu/~gaguilar/PUBLICATIONS/J8.pdf). At 20 and 80 ms we obtained 12.29 and 23.00 mm versus 12 and 22 mm on paper in [Kelly et al. (2003)](https://escholarship.org/uc/item/7373w1nz). A centred 50 ms spray covered an 18 mm beam at normal incidence. At 6° tilt an uncovered crescent occupied 15.6%. Offsets alone of 2 and 3 mm left 7.3% and 14.3% uncovered.

Uncovered area does not predict injured area directly. In a [separate 10 mm beam test](../../../../benchmarks/skin-view.json), a 3.15 mm shift raised peak temperature from 81.94°C to 85.52°C. Five of 256 tiles then had at least one affected cell. Neither alignment had a tile with half its epidermis affected.

## The colour fit

We selected 2,511 cheek spectra including specular reflection from [ISSA v4](https://doi.org/10.6084/m9.figshare.28228571.v4), [Lu et al. (2025)](https://doi.org/10.1038/s41597-025-04857-5). Counts refer to spectra. We included specular reflection in the model and computed unweighted RMS differences from group means across ten wavelengths from 460 to 694 nm. RMS and within-group standard deviation are in percentage points (pp).

We fixed melanin absorption at 585 nm and compared the power laws of [Jacques](https://omlc.org/news/jan98/skinoptics.html) and [Norvang et al.](https://escholarship.org/uc/item/54d8m0g9). The two candidate parameter sets were estimated separately from these cheeks using Prahl spectra and weights of 1/(0.01 + 0.05 × measured reflectance). We then fixed the values and [recomputed both](../../../../benchmarks/skin-spectrum.json) with Bosschaart blood spectra and an 8 mm patch depth. The basal 10 µm of the 70 µm epidermis had triple the pigment concentration. The dermis was 1.2 mm thick.

The paired percentages are melanin / dermal blood. Dermal oxygen saturation was 71% for the −3.33 candidate and 47% for −4.

|Cheek lightness, spectra|−3.33 fractions %|RMS pp|−4 fractions %|RMS pp|Within-group SD pp|
|---|---:|---:|---:|---:|---:|
|L* ≥ 60, 1,193|2.13 / 1.01|1.80|2.0 / 0.94|1.36|3.08–4.09|
|45 ≤ L* < 60, 1,068|4.24 / 1.38|1.15|4.0 / 1.31|0.51|3.03–6.01|
|L* < 45, 250|16.27 / 1.09|0.65|17.2 / 0.55|0.75|1.04–5.45|

**We selected −4.** The lightest group missed the original 1 pp target. After reviewing the blood spectra and within-group variation, we revised the criterion to 1.5 pp. All three groups then met it. Changes in candidate parameters accompany the exponent change. Lightness itself comes from reflectance, so the exercise cannot recover individual pigment or oxygenation. We retained the [initial model](../../../../benchmarks/skin-spectrum-initial.json) for comparison.

* **Held-out forearm spectra.** At 585 and 694 nm, simulated covered skin gave 0.344 and 0.497 versus 0.36 and 0.55 measured by Norvang. Sun-exposed skin gave 0.257 and 0.412 versus 0.26 and 0.48. Both 694 nm results were low. We used melanin absorption inferred from that study's reflectance, so some information was shared.
* **Visible vessel colour.** For a 0.25 mm lumen at 0.30 mm depth we compared the central 0.10 mm radius with a band 0.45–0.75 mm away under D65. With dermal saturation 0.47 and vessel saturation 0.85 the CIELAB differences were ΔL* −5.87, Δa* +3.62 and Δb* −1.55. At vessel saturation 0.47 or 0.75 the fall in b* exceeded half the rise in a*. [Sommer et al. (1997), abstract](https://pubmed.ncbi.nlm.nih.gov/9107296/) reported higher saturation in red leg vessels. The choice of 0.85 for a red vessel is an assumption.

### How damage changes the next observation

Within a pulse, optical coefficients stay fixed. For the next image or exposure, the model quantises 1−exp(−Ω) into up to 17 levels and interpolates between initial and altered coefficients.

* Slowly heated [human whole blood](https://lucris.lub.lu.se/ws/portalfiles/portal/5677759/2297481.pdf#page=8) showed a 39.3% rise in reduced scattering at 633 nm. We carry that factor to other wavelengths at constant g. Following [532 nm pulse measurements](https://bmeoptics.engr.arizona.edu/papers/chemicalandstructuralchanges.pdf#page=7), the altered visible absorption mixes whole blood and [methaemoglobin](https://www.npsg.uwaterloo.ca/data/blood.php) at 25/75 and assumes 150 g/L. We do not extrapolate methaemoglobin absorption to 1064 nm.
* In [porcine dermis](https://doi.org/10.1117/1.JBO.30.10.105003) at 60°C for 2.5 minutes, absorption and reduced scattering at 542–576 nm rose 26.7% and 40.9%, with standard deviations of 56.9 and 36.7 pp. Applying these changes to epidermis, walls, other wavelengths and millisecond exposures is an assumption. We also model [residual void scattering](SKIN_PHASE.md).
* The camera integrates diffuse light over the upper hemisphere under normal illumination. Aperture, gloss and automatic exposure are absent. We integrated the CIE 2019 [1931 2° standard observer](https://doi.org/10.25039/CIE.DS.xvudnb9b) and [D65](https://doi.org/10.25039/CIE.DS.hjfjmt59) on a 1 nm grid with linear interpolation and white normalisation. The derived [colour weights](../../../../drillbench/skin/reflectance.py) retain the sources' [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) terms.

## Reproduce the checks

From the repository root, run the following **without CUDA or simulator dependencies** to compare all four English guides with the published JSON files.

```sh
python3 -m unittest discover -s tests -p 'test_research_skin_english.py'
```

For fresh calculations use [Studio's Python environment](../../../../README.md#install). Small tests use the CPU. The full 7 mm beam regression uses CUDA when available and checks the saved result otherwise. The research scripts default to `cuda:0`. Output goes to a temporary directory. Use [the additional commands](SKIN_CLOSURE.md#reproduce-the-comparisons) for the living vessel, glass cell and radiometry runs.

```sh
. .studio-env/bin/activate
python -m unittest discover -s tests -p 'test_research_skin*.py'
out=$(mktemp -d)
for study in transport heat benchmark vessels epidermis phase edges wall resolution
do
    python -m "scripts.research.skin_$study" --output "$out/$study.json" || break
done
python -m scripts.research.skin_whitening --output "$out/whitening.json" --image "$out/white.png"
python -m scripts.research.skin_view --output "$out/view.json" \
  --image "$out/pair.png" --network-image "$out/network.png"
```

### Optional inputs

For the pulse reconstruction, set `lukac_pdf` to the original 2019 PDF and install Poppler's `pdfimages`. For the spectral comparison set `xlsx` to `ISSA_17_Jan_2025_Yan_Lu.xlsx` from ISSA v4, file 52744241. We could not verify a redistribution licence in the Figshare metadata. We exclude the workbook and individual spectra. Run the following in the same shell as above.

```sh
pdfimages -f 3 -l 3 -j "$lukac_pdf" "$out/p"
python -m scripts.research.skin_shock "$out/p-000.jpg" --output "$out/shock.json"
python -m scripts.research.skin_spectrum "$xlsx" --output "$out/spectrum.json"
```

### MCML and mcxyz

Obtain the original [MCML sources](https://omlc.org/software/mc/mcml/mcml-src/index.html) and [mcxyz bundle](https://omlc.org/software/mc/mcxyz/index.html) separately. Set `mcml_src` and `xyz_src` to absolute directories containing the original MCML C files and header, and the extracted `mcxyz.c`, respectively. Retain the University of Texas M.D. Anderson Cancer Center © 1992 notice. We found no general redistribution permission for both packages and include neither source nor executables.

Only the temporary MCML copy below changes. The two edits extend a returned buffer's lifetime and fix the return type of `main`.

```sh
ref=$(mktemp -d)
python -m scripts.research.skin_transport --prepare "$ref"
cp "$mcml_src"/mcml.h "$mcml_src"/mcml*.c "$ref/"
(
  cd "$ref" || exit 1
  sed -i '191s/char buf/static char buf/' mcmlio.c
  sed -i 's/^char main(/int main(/' mcmlmain.c
  cc -O3 -o mcml-run mcml*.c -lm
  ./mcml-run layers.mci
)
cc -O3 -o "$ref/mcxyz" "$xyz_src/mcxyz.c" -lm
(cd "$ref" && ./mcxyz curve > curve.log)
python -m scripts.research.skin_transport --compare "$ref" --output "$out/transport.json"
```

A clean repeat gave 0.242% for MCML and 0.236% for mcxyz. External random streams and the time-limited photon count in mcxyz can vary. The records include photon counts and depth-bin sums.
