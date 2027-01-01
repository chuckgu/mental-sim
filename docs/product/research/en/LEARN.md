# Learn a laminotomy policy

[한국어](../LEARN.md) · [ROS 2 replay and policy tests](ROS2.md) · [Task and JSON protocol](LAMINOTOMY.md) · [Learning code](../../../../examples/learning/)

**Does giving the robot its observation history help more than quadrupling the demonstrations? Which instructions fail without history?** Compare [ACT](https://huggingface.co/docs/lerobot/v0.4.4/act) policies imitating `careful` on `l4-laminotomy/2`. All cases are synthetic. Recordings and models stay local.

## Prepare the learner

Use Linux, Python 3.12, a C++17 compiler and an available NVIDIA GPU. Run from the repository root. Skip the first line if Studio is installed.

```sh
./studio setup --dependencies-only
python3.12 -m venv .build/learner
. .build/learner/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/learning/requirements.txt
python -c 'import torch; assert torch.cuda.is_available()'
```

If you need a specific [PyTorch build](https://pytorch.org/get-started/locally/), install matching CUDA wheels for torch 2.10.0 and torchvision 0.25.0 before the requirements. Leave Studio’s environment unchanged. ACT downloads standard ImageNet ResNet-18 weights once unless cached.

On a free GPU, `python -m examples.learning.speed` estimates the time for the first model and both possible comparisons from synthetic batches. It saves no weights.

## Run the comparison

```sh
./studio demos .build/demos --task l4-laminotomy/2 --policy careful --patients 100 --workers 4 --with-practice
python -m examples.learning.convert .build/demos .build/lerobot
python -m examples.learning.study .build/lerobot .build/act
```

1. The [recorder](../../../../scripts/research/demos.py) checks the public `drillbench-train/1` draw against practice, evaluation and disclosed ranked cases. Check sealed rounds after disclosure. Reduce `--workers` if needed. Repeating the first line resumes unfinished recordings.
2. The converter writes separate [LeRobot v3](https://huggingface.co/docs/lerobot/v0.4.4/lerobot-dataset-v3) datasets for training and ten practice cases. Each 10 Hz decision contains RGB at 360 × 360, 411 state values including 50 × 8 arm samples, and 21 [control/report values](../../../../examples/learning/features.py). It reopens both datasets and checks all pixels and numbers (`verification.json`). Outcomes stay separate.
3. Each pair uses the same training prefix. Both models use the same sampled starts and seed 1729. Each batch starts seven chunks on motion commands and one on a report. ACT predicts 100 decisions, masks padding and executes only the first. Only the training prefix supplies normalization.

The history model also gets tip position, mean wrist force magnitude, rpm, both valves and water height every second from the start and every half second over the last 15 seconds. A validity bit marks each of 150 slots. No teacher memory, notes, phase or grades enter the model.

## Choose a checkpoint before any rollout

Every **10,000** updates, each policy predicts commands on the same ten practice recordings. The [score](../../../../examples/learning/validation.py) averages two errors with equal weight. One is the patient mean of the scaled absolute error across 13 motion and water controls, capped at one per control. The other is the fraction missing a first report with the correct outcome, tissue and bleeding within two seconds. Recordings end at the teacher’s report. A missing report stays missing.

Start with 100 demonstrations and history. Train in FP32 for **40,000** updates. Keep the lowest score, earliest on ties. This checkpoint must report within two seconds in **8/10** cases, regardless of content. If it fails, the run exits with code 3 before training another model or calling the simulator. Add `--through pilot` to stop after this check. Run the same command without the flag to continue.

`pilot.json` fixes the comparison. Compare the score at **20,000** updates with the minimum across all four checks.

- Within **5%** of the minimum, including equality, use 25, 50 and 100 demonstrations with and without history. Use only the first 20,000 updates for each, including the saved prefix of the first model.
- Otherwise use 25 and 100 demonstrations with and without history. All four get 40,000 updates.

`pilot/curve.svg` keeps the full first run. `curve.svg` and `validation.json` show the comparison, including correct contents, missing reports, early reports and the largest lead. `short_if_early` counts timely completion reports that would shorten the teacher’s final closed-valve interval below 5 s. The simulator scores `release` after the last cut.

## Compare the same cases

Add `--through practice` to pause before evaluation. In ten practice rollouts per model, compare successes minus harms for history at 25 against current inputs at 100. For each size `paired` compares common instruction exposures. `10` means only the current-input policy violated the instruction. `release_timing` pairs recorded leads with live violations by case. Different actions can change the time available to observe bleeding.

Select the highest net success, breaking ties by fewer harms, fewer demonstrations, then current inputs. `selection.json` locks the choice before one evaluation on 18 cases. Interrupted evaluations never retry automatically. `comparison.json` includes the [reference policies](../../../../benchmarks/laminotomy-2.json). Start `./studio serve --evaluation .build/act` and open a path from `replays.json` on that server to see the first violation.

For Gymnasium, use `with LaminotomyEnv("practice") as env:` from [env.py](../../../../examples/learning/env.py). Call `env.reset(options={"index": 0})` then `env.step(action)`. Only training and practice return terminal rewards of +1, −1 or 0 for success, harm or other. Evaluation and ranked sessions give zero and an end reason. Close normally. [Do not force-stop an active MPS client](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html). A cancelled lesson drains work and exits with code 20 without a score.
