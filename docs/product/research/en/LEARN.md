# Learn a laminotomy policy

[한국어](../LEARN.md) · [ROS 2](ROS2.md) · [Task and protocol](LAMINOTOMY.md) · [Learning code](../../../../examples/learning/)

**Check for a report before rollout.** [ACT](https://huggingface.co/docs/lerobot/v0.4.4/act) improved its controls but never reported on ten practice recordings. We compared two targets on 100 synthetic `careful` demonstrations with history. Data and weights stay local.

## Set up a separate learner

Use Linux, Python 3.12, C++17 and an NVIDIA GPU. From the repository root, skip setup if already installed.

```sh
./studio setup --dependencies-only
python3.12 -m venv .build/learner
. .build/learner/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/learning/requirements.txt
python -c 'import torch; assert torch.cuda.is_available()'
```

If needed, install [CUDA wheels](https://pytorch.org/get-started/locally/) for torch 2.10.0 and torchvision 0.25.0 first. ACT downloads ResNet-18 weights once. Estimate runtime with `python -m examples.learning.speed`.

## Record, convert and train

```sh
./studio demos .build/demos --task l4-laminotomy/2 --policy careful --patients 100 --workers 4 --with-practice
python -m examples.learning.convert .build/demos .build/lerobot
python -m examples.learning.study .build/lerobot .build/act
```

- The [recorder](../../../../scripts/research/demos.py) checks `drillbench-train/1` against practice, evaluation and disclosed rounds. Repeat to resume. The converter writes separate [LeRobot v3](https://huggingface.co/docs/lerobot/v0.4.4/lerobot-dataset-v3) training and practice sets, then checks every pixel and number (`verification.json`).
- At 10 Hz, each [sample](../../../../examples/learning/features.py) has a 360 × 360 image, 411 inputs including 50 × 8 arm readings and 21 outputs. History adds tip position, mean force magnitude, rpm, valves and bag height at 1 Hz, 2 Hz over the last 15 s. Empty slots are marked. Grades and teacher memory stay out.
- Seed 1729 selects seven motion starts and one report per batch. ACT predicts 100 steps and uses the first. Scale inputs on training data only.

## Read the report check

Validate every **10,000** updates through **40,000** in FP32. The [score](../../../../examples/learning/validation.py) averages error across 13 controls and the fraction missing a correct report within two seconds. Reporting during motion costs full error. Keep the lowest score, earliest on ties. Require **8/10** timely first reports regardless of content. Records end at the teacher’s report.

After the first model exits with code 3, inspect both report outputs and test the alternative.

```sh
python -m examples.learning.signals .build/lerobot-practice .build/act
python -m examples.learning.study .build/lerobot .build/act-time --through pilot --countdown
```

**One report frame.** Only 100 of 38,202 training decisions carry reports. A chunk starting on a report has just one valid prediction. Across 24,476,538 non-padding positions, only 112,625 (0.46%) were reports. If plausible times look alike, zero can be the median favored by L1. The largest denormalized outputs over 4,267 practice decisions were 0.000133 for completion and 0.06977 for handoff. Both (`x[13]`, `x[14]`) stayed below 0.5. All ten reports were missing. See `report-signals.svg` and `report-signals.json`.

**Time remaining.** ACT predicts time at every decision, capped at 10 s. With identical sampling, outcome, tissue and bleeding now enter the loss at the 7,440,373 positions (30.4%) in the final 10 s. The first prediction below 0.5 s triggers a report. The selected 40,000-update model matched time and content on all ten cases. Nine reports came early, by up to 1.5 s. With the teacher’s valve commands, three of six completion reports would leave just 4.1, 4.1 and 4.6 s to observe. Live violations remain untested. Motion error at 40,000 updates rose from 0.0187 to 0.0357.

![Motion, reporting time and checkpoint selection on the ten practice records](../ACT-REPORT.svg)

## What a full comparison would test

If the **20,000**-update score is within **5%** of the best, `pilot.json` assigns 20,000 updates to 25, 50 and 100 demonstrations. Otherwise use 40,000 for 25 and 100. The score of 0.02638 at 20,000 exceeded the minimum 0.01787 by 47.6%. We stopped after the pilots, leaving all 18 evaluation cases untouched. The second pilot changed timing and content supervision together. Whether history beats quadrupling data or helps follow instructions remains open.

In a full run, `curve.svg` and `validation.json` track reports. `short_if_early` flags reports that cut the closed-valve wait below 5 s. `release_timing` pairs them with violations. After ten practice cases (`--through practice`), `selection.json` locks the best net success for one 18-case evaluation. Open `replays.json` links on `./studio serve --evaluation .build/act`.

[Gymnasium](../../../../examples/learning/env.py) returns terminal rewards only in training and practice. Close `LaminotomyEnv` normally to drain work (exit 20 on cancellation). [Avoid force-stopping MPS clients](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html).
