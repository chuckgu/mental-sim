# Where irrigation enters and where suction helps

[한국어](../INLET.md) · [Task versions](LAMINOTOMY.md#versions) · [Study code](../../../../scripts/research/inlet_study.py) · [1/3 mm data](../../../../benchmarks/inlet.json) · [1/6 mm data](../../../../benchmarks/inlet-fine.json)

**In the simulated groove without bleeding, the clearest view came from irrigating around the lens and keeping suction beside the cut.** During cutting, 86% of green light reached the central view. Even with suction off, lens irrigation gave about as clear a view as side-wall irrigation with suction beside the burr.

## What changed between versions?

Version 1 feeds saline through a side wall. From version 2 it comes from around the lens. To isolate that change, we replayed one narrow cut with the same bone powder for both inlets. We also varied suction placement. Opening suction at −80 mmHg raised inflow from about 170 to 293 mL/min at the same bag height. Chamber pressure fell from about 24 to 15 mmHg.

* **View** is mean central green transmission during material removal. **Floor** measures visibility of the bottom after withdrawal. We watched for four seconds. A dash means the floor never reached 90% in that interval.
* **Beside then inside** keeps suction beside the burr during cutting. Two seconds after withdrawal, the tube enters the groove for 1.6 s.
* The last three columns divide the released mineral volume among the suction tube, portal and residue. Residue includes suspended and settled grains. Rounding can change the sum.

The 1/3 mm grid used eight starts, offset by 0–7 ms. Entries are means ± sample standard deviations. These repeats measure sensitivity to timing on one cut.

|Inlet|Suction|View (%)|To 90% floor (s)|Final floor (%)|Suction (%)|Portal (%)|Residue (%)|
|---|---|---:|---:|---:|---:|---:|---:|
|Side wall|Off|30.3±0.2|—|56.4±4.2|0±0|78±1|22±1|
|Side wall|Portal|46.8±0.4|—|82.5±3.6|61±2|27±2|12±1|
|Side wall|Beside|71.2±0.8|1.5±0.3|96.6±2.8|94±0|3±0|3±0|
|Side wall|Beside then inside|71.2±0.8|1.5±0.3|99.2±0.9|94±0|3±0|2±0|
|Lens|Off|70.2±0.2|1.5±0.3|96.3±2.1|0±0|77±1|23±1|
|Lens|Portal|79.1±0.5|1.4±0.1|100.0±0.0|57±1|37±1|6±0|
|Lens|Beside|86.2±0.3|1.4±0.0|99.9±0.1|84±0|12±0|5±0|
|Lens|Beside then inside|86.2±0.3|1.4±0.0|100.0±0.0|84±0|12±0|4±0|

Moving the tube from the portal to beside the groove improved the cutting view at all eight offsets for either inlet. The mean gain was about 7 percentage points with lens irrigation and 24 with the side wall. The fraction of powder captured by suction moved from 57% to 84% and from 61% to 94%, respectively.

## Can the robot rely on the recovery time?

We repeated each placement once at 1/6 mm. Moving the tube beside the burr still improved the cutting view. The recovery result depended on the inlet.

* **Side wall.** With suction beside the groove the coarse grid predicted 90% floor visibility in 1.5 s. The fine grid reached only 57.8% after four seconds. Moving the tube inside after withdrawal brought the fine-grid result to 100%. A policy using version 1 should check the view again before acting on a timer.
* **Lens.** With suction beside the groove, the floor reached 90% after 1.4 s on the coarse grid and 1.8 s on the fine grid. Moving the tube inside gave no earlier recovery in either run.

A single finer run per placement cannot establish convergence. The model assumes two fine grain sizes (15 and 55 µm) and a mixing ratio. Changing those diameters by a factor of two shifted cutting visibility by [up to 13 percentage points](../LAVAGE.md#방출-가정에-따른-절삭-시야-변화). The study used one groove, motion and suction pressure. It omits blockage by large chips. In [version 2 with bleeding](../LAMINOTOMY-2.md), the tube sometimes had to enter the groove to reveal the floor.

## Reproduce on a GPU

Run from the repository root after [setup](../../../../README.md#install). These commands write to separate local folders and preserve the published data.

```sh
.studio-env/bin/python -m scripts.research.inlet_study .build/inlet --workers 4 --out .build/inlet.json
.studio-env/bin/python -m scripts.research.inlet_study .build/inlet6 --workers 1 --cells 6 --shift 0 --out .build/inlet-fine.json
```
