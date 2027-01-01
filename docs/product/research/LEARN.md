# 시연으로 후궁 절삭 정책 학습하기

[English](en/LEARN.md) · [ROS 2로 시연 재생과 정책 시험](ROS2.md) · [과제와 표준입출력](LAMINOTOMY.md) · [학습 코드](../../../examples/learning/)

**관측 기록을 주는 편이 시연을 네 배로 늘리는 것보다 나은가? 기록이 없으면 어떤 지시를 놓치는가?** `l4-laminotomy/2`에서 `careful`을 따라 배운 [ACT](https://huggingface.co/docs/lerobot/v0.4.4/act)로 두 질문을 살펴봅니다. 환자는 모두 합성이며 시연과 모델은 이 컴퓨터에 남습니다.

## 환경 준비

Linux, Python 3.12, C++17 컴파일러, 사용 가능한 NVIDIA GPU가 필요합니다. 저장소 최상위에서 실행하세요. Studio를 설치했다면 첫 줄은 건너뜁니다.

```sh
./studio setup --dependencies-only
python3.12 -m venv .build/learner
. .build/learner/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/learning/requirements.txt
python -c 'import torch; assert torch.cuda.is_available()'
```

장비에 맞는 [PyTorch 빌드](https://pytorch.org/get-started/locally/)가 필요하면 설치 목록을 적용하기 전에 torch 2.10.0, torchvision 0.25.0의 CUDA 패키지를 먼저 설치하세요. Studio 환경은 그대로 둡니다. ACT는 처음에 ResNet-18의 ImageNet 가중치가 없으면 내려받습니다.

GPU가 비었을 때 `python -m examples.learning.speed`를 실행하면 합성 입력으로 첫 모델과 두 비교안의 소요 시간을 추정합니다. 가중치는 저장하지 않습니다.

## 세 줄로 비교하기

```sh
./studio demos .build/demos --task l4-laminotomy/2 --policy careful --patients 100 --workers 4 --with-practice
python -m examples.learning.convert .build/demos .build/lerobot
python -m examples.learning.study .build/lerobot .build/act
```

1. [시연 기록기](../../../scripts/research/demos.py)가 공개 열쇠 `drillbench-train/1`로 뽑은 환자와 연습·평가·공개된 순위 시험의 중복을 확인합니다. 봉인한 시험은 공개 후 확인합니다. 메모리가 부족하면 `--workers`를 줄이세요. 첫 명령은 끝난 기록을 건너뜁니다.
2. 시연과 연습 10건을 각각 별도 [LeRobot v3](https://huggingface.co/docs/lerobot/v0.4.4/lerobot-dataset-v3) 데이터셋에 씁니다. 0.1초마다 360 × 360 RGB, 팔 신호 50 × 8개를 포함한 상태 411개, [명령·보고 21개](../../../examples/learning/features.py)를 저장합니다. 다시 열어 모든 수치와 화소를 확인하고 `verification.json`에 적습니다. 채점 결과는 따로 둡니다.
3. 한 쌍의 모델은 시연을 앞에서부터 같은 수만큼 쓰고 같은 시점을 뽑습니다. 난수 시드는 1729이며 한 묶음의 시작점 8개 중 7개는 동작, 1개는 보고입니다. 100번의 결정을 예측해 첫 명령만 실행합니다. 학습에 쓰는 시연으로만 정규화합니다.

기록을 보는 모델에는 버 끝 위치, 손목 힘 크기의 평균, 회전수, 두 밸브, 물주머니 높이를 추가합니다. 시작부터 1초마다, 최근 15초는 0.5초마다 담아 150칸 중 빈칸을 표시합니다. 교사의 내부 변수와 메모, 수술 단계, 판정은 넣지 않습니다.

## 시뮬레이션 전 보고 검사

**10,000회** 학습할 때마다 같은 연습 기록 10건에서 명령을 예측합니다. [선택 점수](../../../examples/learning/validation.py)는 두 오차의 평균입니다. 하나는 동작·물 제어 13개의 절대 오차를 항목별로 환산해 각 1에서 제한한 뒤 환자별로 평균한 값입니다. 다른 하나는 교사의 보고와 2초 이내에 결과·조직·출혈이 모두 일치하는 첫 보고를 못 낸 비율입니다. 기록은 교사 보고에서 끝나므로 그때까지 말하지 않으면 누락입니다.

먼저 시연 100건과 관측 기록을 쓰는 모델을 FP32로 **40,000회** 학습합니다. 점수가 가장 낮은 시점, 동점이면 처음 시점을 고릅니다. 이때 **8/10건 이상**에서 교사와 2초 이내에 첫 보고를 해야 합니다. 내용은 달라도 됩니다. 미달하면 다른 모델 학습과 시뮬레이터 실행 전에 코드 3으로 종료합니다. 마지막 명령에 `--through pilot`을 붙이면 여기까지 확인하고, 빼고 다시 실행하면 이어 갑니다.

**20,000회 시점**의 점수를 네 번의 검사 중 최솟값과 견주어 `pilot.json`에 비교 조건을 고정합니다.

- 점수가 최솟값의 1.05배 이하이면(차이 **5%** 이내) 시연 25·50·100건마다 기록 유무를 비교합니다. 첫 모델도 따로 저장해 둔 20,000회까지의 결과만 써서 여섯 모델의 학습 횟수를 맞춥니다.
- 5%를 넘으면 시연 25·100건만으로 네 모델 모두 40,000회까지 비교합니다.

`pilot/curve.svg`는 첫 모델의 전체 곡선입니다. `curve.svg`와 `validation.json`에서 비교 대상별 선택 시점, 내용 정답 수, 누락 수, 앞선 보고 수와 최대 시간차를 봅니다. `short_if_early`는 교사의 동작을 그대로 두고 2초 안에서 완료 보고만 앞당기면 두 밸브를 잠근 시간이 5초 미만이 되는 수입니다. 실제 `release`는 마지막 절삭 뒤의 관찰 시간으로 판정합니다.

## 같은 환자에서 비교하기

마지막 줄에 `--through practice`를 붙이면 평가 직전까지 실행합니다. 연습 10건에서 성공 수에서 해로움 수를 뺀 값으로 기록 포함 25건과 현재 관측 100건을 견줍니다. `paired`는 같은 시연 수에서 두 모델 모두 지시가 적용된 환자만 셉니다. `10`은 현재 관측 모델만 위반했다는 뜻입니다. `release_timing`에서 앞선 보고와 실제 위반을 환자별로 견줍니다. 동작이 달라지면 관찰 시간도 달라질 수 있습니다.

성공 수에서 해로움 수를 뺀 값이 가장 큰 모델을 고릅니다. 같으면 해로움이 적은 쪽, 시연이 적은 쪽, 현재 관측만 쓰는 쪽 순입니다. `selection.json`에 고정하고 평가 18건을 한 번만 실행합니다. 평가 도중 끊겨도 자동 재시도하지 않습니다. `comparison.json`에 [기준 정책](../../../benchmarks/laminotomy-2.json)도 함께 나옵니다. `./studio serve --evaluation .build/act`로 서버를 띄우고 `replays.json`의 경로를 열면 첫 위반을 볼 수 있습니다.

Gymnasium은 [env.py](../../../examples/learning/env.py)의 `with LaminotomyEnv("practice") as env:` 안에서 `env.reset(options={"index": 0})`과 `env.step(action)`으로 씁니다. 종료 보상은 시연·연습에서만 성공 +1, 해로움 −1, 나머지 0입니다. 평가·순위 시험은 항상 0이며 종료 이유만 줍니다. [MPS 사용 중 강제 종료하지 마세요](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html). 환경을 정상적으로 닫으면 취소한 `lesson`이 남은 계산을 끝내고 판정 없이 코드 20으로 종료합니다.
