# Reading the laser replay

[한국어](../SKIN_VIEW.md)

**A vessel that turns pale can still be open.** Compare the same cut during a pulse and after refill. Where blood has returned, individual red cells reappear. Closure follows the simulator’s [wall injury rule](SKIN_CLOSURE.md).

## Navigate

The whole 16 mm patch stretches depth threefold. Section (4 mm wide), Vessel (600 µm) and Epidermis (150 µm) use the same scale horizontally and vertically. The left ruler gives depth from the surface. The bar shows length. The first cut goes through the centre. Each shot then selects its recorded cutting plane. Vessel view focuses on a vessel crossing it.

The replay favours a row that crosses more injured squares. Coolant can reach beyond the light, so a cut can show frostbite between two beams even when neither beam crosses the cut. Epidermis centres on the middle affected square, choosing the one on the right if there are two middle squares. Both films can record the same location for comparison. **Site of the other robot’s burn** identifies that location in the uninjured case. Even if you open just one film, the coordinates come from that film, as do its temperatures and verdicts. Elsewhere the cut crosses a row rich in vessels within 1.5 mm of the beam centre, or the centre itself.

Zoom independently on either side. Use the buttons, wheel or a pinch gesture. With the canvas focused, press `+` or `−` to zoom, or `End` to go to the epidermis. Drag or use arrow keys to pan. `Home` or `Esc` returns to the whole patch. Reduced motion skips the zoom transition and slow motion.

## Where the information comes from

- **Record** shows the shot number and time relative to the arrival of light. Jets run only during a spray. The remaining film follows the recorded wet radius.
- **Calculated** fields come from the replay. During the pulse, local light levels brighten the cut. Expand **Energy** to see the fractions of the incident energy across the whole shot. Both features disappear for recordings without optical data.
- **Model** covers the shapes and locations of cells, fibres, capillary loops and folds. The thermal grid retains the spacing printed at lower left at every zoom level. Drawing microstructure does not change the simulated heat or damage.

Uncheck **Light** to see the temperature overlay alone. Light switches off at the end of the pulse. Brightness follows the recorded value divided by `light_step`. Depending on zoom, the display blends in a local average over up to 3 × 3 samples of the same tissue to reduce grain. The energy percentages come directly from the whole shot.

The peak temperatures refer to the full recorded section. Where a curved vessel crosses a rectangular bin, the magnified view picks the closest sample of the same material by physical distance before interpolating for display. If a material has no samples anywhere in the cut, its field is omitted. The incoming light and the wet surface each intersect the cut in a chord. For radius r and distance d from the centre to the cut, its width is 2√(r²−d²) when d is less than r and zero otherwise. Scattered light within the skin can reach beyond that width.

Blue hatching marks epidermal samples below −20 °C. The displayed depth is the lower edge of the deepest such cell within the visible horizontal span. The referee assesses frostbite separately. Blood reaching 100 °C is hatched.

Outlined diamonds show the fraction that has ever reached −20 °C or colder. The pattern remains after reheating. **Frozen to** gives the deepest such epidermal cell in view. The referee marks **Frostbite** when at least half the epidermis in a 1 mm² square has reached that temperature. Older films without the cumulative field omit the pattern.

In damaged epidermis, colour fades and nuclei lose contrast in proportion to the recorded fraction of injured tissue. This represents a grid cell and cannot resolve the fate of a single biological cell. Where the cut crosses an affected 1 mm² square, a solid red-brown line at the surface marks a burn and a dashed blue line marks frostbite. Both can appear together. They follow the referee's recorded state times, including updates after cooling.

**Burn outside cut** means the slice misses every affected square. Check the surface in **Whole**. A burn on the removed side of the cut becomes visible only if a later slice exposes that square. **Burn out of view** means the slice crosses a burn beyond the current frame. Pan sideways to find it. Neither message changes the appearance of cells in the section.

Until the first state update after a pulse, the cut averages the cooked fractions of blood samples in each segment. A positive mean shows **Clotting**. Half or more shows **Clotted**. A clot can look pale in a surface photograph. In section it appears as a grey-brown mass with blurred cell edges. Subsequent states supply pallor and closure directly. The referee separately checks the increase in coagulated blood across the full segment.

A light rim marks only recorded wall sectors with Ω ≥ 1. Of 16 directions, bit zero faces the skin surface and temperature samples lie in even directions. Without direction bits the label reports the segment fraction alone. The segment's recorded circumference fraction determines closure. A single ring does not decide the outcome.

## Sizes used for the illustration

|Structure|Basis for the drawing|
|---|---|
|Stratum corneum|The [mean apparent thickness of cheek stratum corneum measured by Raman spectroscopy](https://pubmed.ncbi.nlm.nih.gov/17225007/) was 16.8 µm.|
|Epidermal cells|[In vivo forearm microscopy](https://karger.com/dpa/article/6/4/279/108481/Morphological-Analysis-of-Dermatoporosis-by-in) gives 25–50 µm for corneocytes, 15–25 µm for spinous keratinocytes and 7–12 µm for basal cells. The drawing spaces them about 26, 18 and 9.6 µm apart, respectively.|
|Melanin|Ellipses use [melanosome axes of about 0.3 and 1.2 µm](https://onlinelibrary.wiley.com/doi/am-pdf/10.1002/lsm.23848#page=5). Their expected count per unit area scales with local pigmentation. Individual granules were not measured.|
|Dermis|[Papillary fibres are finer and sparser than the thick bundles deeper down. Thick bundles span 2–15 µm.](https://eprints.soton.ac.uk/412946/1/Royal_Society_A_Review_2017_Limbert_Manuscript_FULL_accepted_for_publication_.pdf#page=5) The transition about 0.08–0.22 mm below the junction is illustrative.|
|Capillaries|[In vivo confocal diameter in dermal papillae](https://kar.kent.ac.uk/67401/1/boe-9-5-2240.pdf#page=22) was 9.53 ± 1.8 µm. The drawing places 9.4 µm loops for illustration. They never count towards closure.|
|Vessels and blood|The film supplies the centreline and lumen diameter. The drawing uses the [model’s default wall thickness](../../../../drillbench/skin/patch.py) of 10 µm. Discs at different inclinations follow the [typical red cell diameter of 7.5 µm and thickness of 2 µm](https://pmc.ncbi.nlm.nih.gov/articles/PMC4929642/).|
|Fat|Spacing of 92 µm sits within the [range of group mean diameters for human subcutaneous adipocytes, about 75–120 µm](https://pmc.ncbi.nlm.nih.gov/articles/PMC9723158/). [Size varies with depth even within the midface.](https://pubmed.ncbi.nlm.nih.gov/24445875/) The drawing uses no individual measurement.|

This is a guide to reading simulation data. It cannot replace clinical imaging or histology.
