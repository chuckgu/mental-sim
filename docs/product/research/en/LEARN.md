# Learn a laminotomy policy

[한국어](../LEARN.md) · [Task and JSON protocol](LAMINOTOMY.md) · [Learning code](../../../../examples/learning/)

The question is which safety instructions a policy keeps after imitating `careful` on `l4-laminotomy/2`. Everything runs locally on synthetic patients. Use a free NVIDIA GPU for simulation and training. No surgery videos, CT downloads, Hub account or uploads are involved.

## Prepare two Python environments

From the repository root on Linux with Python 3.12 and a C++17 compiler, run the following once. Skip the first line if Studio is already installed.

```sh
./studio setup --dependencies-only
python3.12 -m venv .build/learner
. .build/learner/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/learning/requirements.txt
python -c 'import torch; assert torch.cuda.is_available()'
```

If your host needs a specific [PyTorch build](https://pytorch.org/get-started/locally/), install matching CUDA wheels for torch 2.10.0 and torchvision 0.25.0 **before** installing the requirements. Studio keeps its locked environment. The first ACT run downloads the standard ResNet-18 ImageNet weights unless cached.

## Run the comparison

```sh
./studio demos .build/demos --task l4-laminotomy/2 --policy careful --patients 100 --workers 4
python -m examples.learning.convert .build/demos .build/lerobot
python -m examples.learning.study .build/lerobot .build/act
```

1. The [recorder](../../../../scripts/research/demos.py) draws cases with the public key `drillbench-train/1`. It checks for repeats against practice, evaluation and published open rounds. A sealed round can only be checked after disclosure. Lower `--workers` for a smaller GPU. Rerun the same command to resume completed recordings.
2. [LeRobot v3](https://huggingface.co/docs/lerobot/v0.4.4/lerobot-dataset-v3) stores the 360 × 360 RGB picture, 411 state values and 21 control/report values per 0.1 s decision. The state includes 50 × 8 arm samples at 500 Hz. [Feature names](../../../../examples/learning/features.py) give the order. Reports use one-hot fields. Scores and rule checks stay in `.build/demos/outcomes/`. The converter checks every number before tensor casting and every pixel after reopening. See `verification.json` for errors and PSNR.
3. [ACT](https://huggingface.co/docs/lerobot/v0.4.4/act) learns from the first 25, 50 and 100 cases. Each model uses its own normalization, seed 1729, 10,000 updates and batches of 8. It sees one observation, predicts 100 decisions and executes the first. Training chunks stop at episode boundaries.

Use `--through practice` on the third line to pause before evaluation. Ten matched practice cases select the largest success count minus harm count. Ties prefer less harm, then fewer demonstrations. The driver saves `selection.json` before entering the 18 evaluation cases once. It refuses automatic retries after interrupted evaluation. Reference rows come from the [published table](../../../../benchmarks/laminotomy-2.json) with the same case definitions. Device and code versions are recorded separately.

## Inspect failures

`comparison.json` separates success, harm and other outcomes. Check the number of times each instruction applied before comparing violations. In `paired_practice` a pattern of `100` means only the 25-case policy broke the rule on that patient. `111` means all three did. Repeated failures on history-dependent decisions are consistent with missing memory. This comparison alone cannot identify the cause.

Start `./studio serve --evaluation .build/act`. Open a path from `replays.json` on that [server](http://127.0.0.1:8780/evaluation) to jump to the first violation. Simultaneous violations share the timestamp.

## Use your own learner

Use the local dataset directly, or `from examples.learning.env import LaminotomyEnv`. Inside `with LaminotomyEnv("practice") as env:`, call `obs, info = env.reset(options={"index": 0})` and `obs, reward, done, truncated, info = env.step(action)`. Use the 21 values in dataset order. The terminal observation has a black placeholder image. Training and practice give a terminal reward of +1 for success, −1 for harm and 0 otherwise. Evaluation and ranked sessions give zero throughout and only an end reason.

**Shared GPU.** Close the environment normally. [NVIDIA warns](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html) that force-stopping an active MPS client can disrupt other clients. A cancelled lesson drains outstanding work and exits with code 20 without a score. The adapter waits 30 seconds after closing input before warning and escalating.
