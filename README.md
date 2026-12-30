# DrillBench Studio · mental-sim

A local research workbench for testing robot actions on an L4 spine fixture. A torque-driven six-joint arm, voxel removal, synthetic soft tissue, tracer transport and endoscope rendering share one simulated state. Use the same projects in Python and the browser.

척추 로봇 연구용 시뮬레이터입니다. VerSe CT 12개에서 로봇 배치와 공구 형상을 바꾸고, 절삭·회수·탐침의 결과를 재현합니다. 같은 시점에서 다른 행동으로 분기하고 위치 오차와 명령 지연을 바꿔 실패를 비교할 수 있습니다.

**Research use only.** Model forces, thermal response, flow and tissue deformation have no clinical calibration. No hardware interface, patient-specific planning or medical use is provided. The public tracks measure replay on known cases.

## Local setup

The initial test platform is Ubuntu 24.04 on ARM64, CPython 3.12, a C++17 compiler, curl and a Chromium browser with WebGL. GPU rendering uses Warp when CUDA is available. Public CT files are provisioned separately. Consult [data and dependency notices](NOTICE.md) first.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-studio.txt
export OPENBLAS_NUM_THREADS=1
python -m drillbench.studio.fixtures
./scripts/studio.sh serve
```

Open [Studio](http://127.0.0.1:8780/) on the same machine. The service binds to the loopback address. Keep a separate local workspace for tests with `--workspace /path/to/workspace`.

## Policy example

```python
import json
from pathlib import Path
from drillbench.studio.sdk import make_entry, example_policy

entry = make_entry("quick", "example-v1", example_policy)
Path("submission.json").write_text(json.dumps(entry))
```

Use **Leaderboard → Submit actions** to recompute the entry. The quick protocol contains four trials on two CTs. The stress protocol contains 24 trials on four other CTs. Each entry is a fixed sequence of 105 requests per trial. Server-side scoring never runs arbitrary participant code. An action replay cannot establish whether a participant used privileged information.

## What is included

- The studio runtime, browser client, Python policy interface and reproducible baseline results.
- Public source manifests and a builder for the CT fixtures. The repository contains no raw CT scans, real surgical footage, trained model weights or user workspaces.
- [Product plan](docs/product/research/PLAN.md) with validation work remaining. Cosmos-H Transfer remains a future optional visual comparison channel. The current optical path renders the simulation directly.

## Developer checks

```bash
python -m unittest discover -s tests -v
```

Do not commit recordings, credentials, patient information or exported workspaces. See [NOTICE.md](NOTICE.md) for attribution and reuse boundaries.
