# 시연으로 후궁 절삭 정책 학습하기

[English](en/LEARN.md) · [ROS 2](ROS2.md) · [과제와 표준입출력](LAMINOTOMY.md) · [학습 코드](../../../examples/learning/)

**로봇을 움직이기 전에 첫 보고가 나오는지 확인하세요.** 연습 기록 10건에서 [ACT](https://huggingface.co/docs/lerobot/v0.4.4/act)의 동작 오차는 줄었지만 보고는 한 번도 나오지 않았습니다. 같은 관측 기록과 `careful` 시연 100건으로 보고까지 남은 시간을 배우는 방법도 시험했습니다. 환자는 모두 합성이며 기록과 모델은 이 컴퓨터에 남습니다.

## 학습 환경 준비

Linux, Python 3.12, C++17 컴파일러와 사용 가능한 NVIDIA GPU가 필요합니다. 저장소 최상위에서 실행하세요. Studio를 설치했다면 첫 줄은 건너뜁니다.

```sh
./studio setup --dependencies-only
python3.12 -m venv .build/learner
. .build/learner/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/learning/requirements.txt
python -c 'import torch; assert torch.cuda.is_available()'
```

장비에 맞는 [CUDA 패키지](https://pytorch.org/get-started/locally/)가 필요하면 설치 목록을 적용하기 전에 torch 2.10.0과 torchvision 0.25.0을 설치하세요. ACT는 처음에 ResNet-18의 ImageNet 가중치를 내려받습니다. `python -m examples.learning.speed`로 가중치를 저장하지 않고 학습 시간을 어림할 수 있습니다.

## 시연, 변환, 학습

```sh
./studio demos .build/demos --task l4-laminotomy/2 --policy careful --patients 100 --workers 4 --with-practice
python -m examples.learning.convert .build/demos .build/lerobot
python -m examples.learning.study .build/lerobot .build/act
```

- [시연 기록기](../../../scripts/research/demos.py)는 `drillbench-train/1`로 뽑은 환자가 연습·평가·공개된 순위 시험과 겹치는지 검사합니다. 기록 명령은 다시 실행하면 이어집니다. 변환기는 학습과 연습을 별도 [LeRobot v3](https://huggingface.co/docs/lerobot/v0.4.4/lerobot-dataset-v3) 자료로 저장하고 모든 화소와 수를 대조합니다(`verification.json`).
- 0.1초마다 화면 360 × 360, 팔 50 × 8을 포함한 상태값 411개, [명령과 보고](../../../examples/learning/features.py) 21개를 담습니다. 기록 모델에는 버 끝 위치, 손목 힘 크기의 평균, 회전수, 두 밸브, 물 높이를 1초마다, 최근 15초는 0.5초마다 줍니다. 빈칸은 표시합니다. 판정과 교사의 내부 변수는 주지 않습니다.
- 난수 씨앗은 1729로 같고, 묶음마다 동작 7곳과 보고 1곳에서 시작합니다. 학습 자료로만 정규화하고, 100번의 결정을 예측해 첫 명령을 씁니다.

## 첫 보고 검사

FP32로 **40,000회**까지 학습하며 **10,000회**마다 연습 기록 10건을 읽습니다. [선택 점수](../../../examples/learning/validation.py)는 제어 13개의 정규화한 오차와 2초 안에 첫 보고의 시각과 내용을 모두 맞히지 못한 비율의 평균입니다. 교사가 움직일 때 보고하면 그 시점의 동작 오차를 1로 셉니다. 점수가 가장 낮은 시점을 고르고 동점이면 앞선 쪽을 씁니다. 다음 단계로 가려면 내용과 무관하게 **8/10** 이상에서 첫 보고 시각이 교사와 2초 안에 맞아야 합니다. 기록은 교사의 보고에서 끝나므로 그 뒤에 보고할지는 알 수 없습니다.

첫 모델은 코드 3으로 멈췄습니다. 아래 순서로 보고 출력을 확인하고 새 표적을 시험합니다.

```sh
python -m examples.learning.signals .build/lerobot-practice .build/act
python -m examples.learning.study .build/lerobot .build/act-time --through pilot --countdown
```

**마지막 한 장면에만 보고를 표시할 때** 학습 결정 38,202개 중 보고는 100개입니다. 보고에서 시작하면 유효한 예측은 1개뿐입니다. 빈칸을 뺀 예측 위치 24,476,538개 중 보고는 112,625개(0.46%)였습니다. 비슷한 장면에서 시각이 조금씩 달라지면 L1 손실이 택하는 중앙값은 0일 수 있습니다. 연습 결정 4,267개에서 정규화를 푼 출력의 최댓값은 완료 0.000133, 인계 0.06977이었습니다. 두 출력(`x[13]`, `x[14]`) 모두 문턱 0.5에 못 미쳐 10건을 모두 놓쳤습니다. 환자별 경과는 `report-signals.svg`와 `report-signals.json`에 남습니다.

**남은 시간을 배울 때** 학습 표적은 최대 10초입니다. 같은 표본 순서에서 마지막 10초의 7,440,373개 위치(30.4%)에만 결과·조직·출혈을 가르칩니다. 남은 시간은 매번 예측하고 0.5초 미만이면 보고합니다. 선택된 40,000회 모델은 10건 모두 시각과 내용이 맞았습니다. 9건은 최대 1.5초 빨랐습니다. 교사의 밸브 조작을 그대로 두면 완료 보고 6건 중 3건은 4.1·4.1·4.6초만 관찰합니다. 실제 위반은 아직 판정하지 않았습니다. 동작 오차는 같은 40,000회에서 0.0187에서 0.0357로 커졌습니다.

![같은 연습 기록에서 본 동작 오차, 첫 보고 시각, 선택 점수](ACT-REPORT.svg)

## 비교를 진행할 때

앞으로 비교할 때 `pilot.json`에서 **20,000회** 점수가 최솟값의 **5%** 이내면 시연 25·50·100건을 20,000회씩, 그 밖에는 25·100건을 40,000회씩 비교합니다. 이번 20,000회 점수 0.02638은 최솟값 0.01787보다 47.6% 높았습니다. 기록이 있는 100건 모델까지만 시험했고 평가 18건은 열지 않았습니다. 시간 예측과 보고 내용의 학습 구간을 함께 바꿔 두 효과를 나눌 수 없습니다. 기록을 주는 편이 시연을 네 배로 늘리는 것보다 나은지, 어느 지시에 기억이 필요한지는 아직 모릅니다.

전체 비교의 `curve.svg`와 `validation.json`에 시각과 내용을 남깁니다. `short_if_early`는 완료 보고가 빨라 두 밸브를 잠근 시간이 5초 미만이 될 경우입니다. `release_timing`에서 실제 위반과 대조합니다. `--through practice`로 연습 10건에서 멈출 수 있습니다. 성공 수에서 해로움 수를 뺀 값이 큰 모델을 고르고, 같으면 해로움이 적은 쪽, 시연이 적은 쪽, 현재 관측만 쓰는 쪽 순입니다. `selection.json`에 고정한 뒤 평가 18건을 한 번만 실행합니다. `./studio serve --evaluation .build/act`에서 `replays.json`의 경로로 재생합니다.

[Gymnasium](../../../examples/learning/env.py)은 `with LaminotomyEnv("practice") as env:` 안에서 `env.reset(options={"index": 0})`과 `env.step(action)`으로 씁니다. 학습·연습에서만 종료 보상(+1, −1, 0)을 줍니다. [MPS 사용 중 강제 종료하지 마세요](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html). 정상 취소하면 계산을 마치고 판정 없이 코드 20으로 종료합니다.
