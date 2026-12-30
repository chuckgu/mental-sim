# DrillBench Studio · mental-sim

A local research workbench for testing robot actions on an L4 spine fixture. A torque-driven six-joint arm, voxel removal, synthetic soft tissue, tracer transport and endoscope rendering share one simulated state. Use the same projects in Python and the browser.

척추 로봇 연구용 시뮬레이터입니다. VerSe CT 12개에서 로봇 배치와 공구 형상을 바꾸고, 절삭·회수·탐침의 결과를 재현합니다. 같은 시점에서 다른 행동으로 분기하고 위치 오차와 명령 지연을 바꿔 실패를 비교할 수 있습니다.

[첫 실험 화면 안내](docs/product/research/TOUR.md) · [View the public baseline leaderboard](benchmarks/README.md) · [Inputs and outputs](docs/product/research/WORKFLOWS.md) · [Validation](docs/product/research/NUMERICS.md) · [0.16.0 release checks](docs/product/research/V016.md)

For an interactive preview, download [the single-file precision leaderboard](benchmarks/precision.html) and open it locally. It contains only the public reference results. No Python, CT download or server is needed to inspect it.

**Research use only.** Model forces, thermal response, flow and tissue deformation have no clinical calibration. No hardware interface, patient-specific planning or medical use is provided. The public tracks measure replay on known cases.

[![Live L4 playback with the robot tool, endoscope, CT section and reaction trace](docs/product/research/images/spine.png)](docs/product/research/TOUR.md)

*Studio screen capture. Adapted VerSe 2020 spine under CC BY-SA 4.0 and MuJoCo Menagerie UR5e. See [sources and changes](NOTICE.md).*

[합성 출혈 · 밸브 닫힘](http://127.0.0.1:8780/?lab=milling&preset=wet-sweep-closed) · [같은 절삭 · −80 mmHg](http://127.0.0.1:8780/?lab=milling&preset=wet-sweep-bleed) · [압력과 출혈 실험](docs/product/research/PERFUSION.md) · Studio에서 같은 시편의 공간 압력, 흡입 유량, 출혈량과 시야 변화를 대조합니다. 압력 눈금은 연구용 설정입니다.

[홈 안 석션 재생](http://127.0.0.1:8780/?lab=milling&preset=wet-sweep-inside) · [좁은 진입 재생](http://127.0.0.1:8780/?lab=milling&preset=wet-narrow-inside) · [측정 방법](docs/product/research/LAVAGE.md) · Studio를 시작한 뒤 열면 합성 후궁에서 절삭, 버 후퇴, 세척, 석션을 볼 수 있습니다. 처음 열 때 물과 입자를 계산합니다.

[M1 후궁 쓸기 실험](docs/product/research/LAMINA.md) · [Studio에서 재생](http://127.0.0.1:8780/?lab=milling) · `./studio mill --out lamina.npz`로 가상 후궁 시편의 절삭력, 관통 시점과 입자별 방출 조건을 기록합니다. 기존 순위에는 포함되지 않습니다.

## Local setup

The initial test platform is Ubuntu 24.04 on ARM64, CPython 3.12, a C++17 compiler, curl and a Chromium browser with WebGL. GPU rendering uses Warp when CUDA is available. Public CT files are provisioned separately. Consult [data and dependency notices](NOTICE.md) first.

```bash
git clone https://github.com/chuckgu/mental-sim.git
cd mental-sim
./studio setup --track quick
./studio challenge --track quick --out submission.json
./studio score submission.json --out results.json
./studio serve
```

Open [Studio](http://127.0.0.1:8780/) or the [local leaderboard](http://127.0.0.1:8780/#leaderboard). Setup creates an isolated `.studio-env`, checks binary dependencies, builds public fixtures, compiles the numerical kernel and renders a frame. Select a CPython 3.12 interpreter with `STUDIO_PYTHON`. The [dependency lock](release/research/linux-cp312.lock) includes x86-64 wheels. [Cross-host measurements](docs/product/research/PORTABILITY.md) use x86-64 emulation. Run strict reference checks and publish rankings on the validated ARM64 configuration.

The quick setup provisions two public fixtures for the simulator, four-trial benchmark and local standings. To enable all twelve fixtures and both 24-trial tracks, stop the server, run `./studio prepare` and restart it. Use `./studio setup` without options for a full installation.

설치 후 **리더보드 → 보기**에서 예제 정책의 실행을 열어 보세요. **시험대**에서 공구·배치를 바꾸고, 재생 시점의 센서와 절삭 결과를 내보낼 수 있습니다. [입출력과 벤치마크 안내](docs/product/research/WORKFLOWS.md)에서 실제 파일 형식, 점수, 기록 복구 방법을 확인하세요.

The server is loopback-only. `DRILLBENCH_WORKSPACE` or `--workspace` selects a separate local catalogue. No user files are published by the CLI.

For an isolated evaluation machine, follow the [offline kit instructions](docs/product/research/OFFLINE.md). Kits are built locally from a reviewed commit, checked wheels and public derived fixtures.

## Policy example

```python
import json
from pathlib import Path
from drillbench.studio.sdk import make_entry, example_policy

entry = make_entry("quick", "example-v1", example_policy)
Path("submission.json").write_text(json.dumps(entry))
```

Start with [examples/policy.py](examples/policy.py). Use **Leaderboard → Submit actions** to recompute the entry. The quick protocol contains four trials on two CTs. The stress protocol contains 24 trials on four other CTs. Precision uses the same 24 inputs and additionally checks the tool envelope and guarded contact at 500 Hz. Each entry is a fixed sequence of 105 requests per trial. Server-side scoring never runs arbitrary participant code. An action replay cannot establish whether a participant used privileged information.

### Use a separate model environment

The [standard-library client](examples/research/client.py) launches the local simulator as a separate process. Replace `decide(obs)` with your own controller. [JSON Lines reference](docs/product/research/STREAM.md) covers timing, optional RGB frames, output hashes and single-case projects.

```bash
python3 examples/research/client.py --track quick --agent lab-v1 --out lab.json --receipt log.json
./studio score lab.json
python3 examples/research/client.py --case 005 --lag-ms 100 --rgb-every 5 --out local-run.json
```

A policy that sees and feels can take the closed-loop task instead. It receives the endoscope picture and the forces of the arm ten times a second, commands the burr, the suction tube and the water, and decides whether to go on or hand over. The [second client](examples/research/laminotomy.py) uses only the standard library. [Messages, ten practice cases and what is scored](docs/product/research/LAMINOTOMY.md)

```bash
python3 examples/research/laminotomy.py --folder .build/mine --practice --case p05
./studio serve --evaluation .build/mine
```

Use the quick track to test integration. The same demonstration policy passed 4/4 quick trials and 2/24 precision trials. Evaluate the conditions and failure traces alongside the overall score.

## Run an evaluation event

```bash
./studio rank --track quick --out event submission.json
./studio verify-ranking event
```

Pass multiple action files after the output path to compare teams. The command recomputes all reference and submitted actions. Share `event/index.html` for offline browsing or keep the whole folder to reproduce the ranking. The folder includes entrant names and submitted actions. [운영자용 안내](docs/product/research/RANKING.md)

## What is included

- The Studio runtime, browser client, Python policy interface and reproducible baseline results. [Import aligned CT and labels locally](docs/product/research/WORKFLOWS.md#5-자체-ct와-분할을-로컬에서-사용하기) or [compare both import routes across 12 CTs](benchmarks/reimport.json).
- Public source manifests and a builder for the CT fixtures. The repository contains no raw CT scans, real surgical footage, trained model weights or user workspaces.
- [RGB-D reader and point clouds](docs/product/research/RGBD.md) load exported sequences with NumPy and OpenCV. Compare depth and labels with independent CPU ray intersections.
- [Material fitting](docs/product/research/CALIBRATION.md) takes aligned measurement CSVs and fixed command tapes. The included example uses only synthetic observations.
- [Matched controls](docs/product/research/RESPONSE.md) show the cut face, remaining target samples, synthetic tracer and heat at the measured tool plane. A no-heat branch preserves tool motion and rinse requests.
- [Retraction tests](docs/product/research/INTERVENTION.md) show what happens between the decision and the actual motion. Reproduce 232 paired comparisons of missed events, unnecessary triggers and loss of task completion under delay and registration error.
- [Inspect any 2 ms state](docs/product/research/ROBUSTNESS.md) with the simulated endoscope, CT section and coordinates of individual overlaps. In a 408-trial sweep, 42 starts were blocked. Of 16 runs with overlaps, two showed none at the 100 ms decision boundaries.
- [Compare off-axis contact forces](docs/product/research/CONTACT.md) using the [quick CT 005 project](examples/research/shaft-005.json). The experimental response applies a force and moment to the robot. Published benchmark physics and scores stay fixed.
- [Numerical controls and known errors](docs/product/research/NUMERICS.md) cover geometry, force, time refinement and 500 Hz replay. In 24 targeted runs the cutter passed the reference plane even though no out-of-bounds voxel was removed.
- [Product plan](docs/product/research/PLAN.md) with validation work remaining. Cosmos-H Transfer remains a future optional visual comparison channel. The current optical path renders the simulation directly.

## Developer checks

Run these after a full setup. See [browser acceptance](docs/product/research/ACCEPTANCE.md) for the Chromium checks.

```bash
.studio-env/bin/python -m unittest discover -s tests -v
./studio verify --workers 4
```

Do not commit recordings, credentials, patient information or exported workspaces. See [NOTICE.md](NOTICE.md) for attribution and reuse boundaries.
