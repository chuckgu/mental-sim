# 시연으로 후궁 절삭 정책 학습하기

[English](en/LEARN.md) · [과제와 표준입출력](LAMINOTOMY.md) · [학습 코드](../../../examples/learning/)

`l4-laminotomy/2`에서 `careful`을 보고 배운 정책이 어떤 안전 지시를 지키는지 비교합니다. 합성 환자만 사용하며 수술 영상과 CT를 가져오지 않습니다. 시연과 모델은 이 컴퓨터에 남습니다. 시뮬레이션과 학습에는 사용 가능한 NVIDIA GPU가 필요합니다.

## 환경 준비

Linux, Python 3.12, C++17 컴파일러를 준비하고 저장소 최상위에서 실행합니다. Studio를 이미 설치했다면 첫 줄은 건너뜁니다. Studio와 학습 환경은 서로 다른 파이썬을 씁니다.

```sh
./studio setup --dependencies-only
python3.12 -m venv .build/learner
. .build/learner/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/learning/requirements.txt
python -c 'import torch; assert torch.cuda.is_available()'
```

장비에 맞는 [PyTorch 빌드](https://pytorch.org/get-started/locally/)가 따로 필요하면 설치 목록을 적용하기 전에 torch 2.10.0, torchvision 0.25.0의 CUDA 패키지를 먼저 설치하세요. ACT는 처음에 ResNet-18의 ImageNet 가중치가 없으면 내려받습니다.

## 세 줄로 비교하기

```sh
./studio demos .build/demos --task l4-laminotomy/2 --policy careful --patients 100 --workers 4
python -m examples.learning.convert .build/demos .build/lerobot
python -m examples.learning.study .build/lerobot .build/act
```

1. [시연 기록기](../../../scripts/research/demos.py)가 공개 열쇠 `drillbench-train/1`로 환자를 뽑습니다. 연습, 평가, 열쇠가 공개된 순위 시험과 중복을 확인합니다. 봉인된 시험은 공개 뒤 확인할 수 있습니다. 메모리가 부족하면 `--workers`를 줄이세요. 같은 명령을 다시 실행하면 끝난 기록을 확인한 뒤 남은 환자부터 이어갑니다.
2. [LeRobot v3](https://huggingface.co/docs/lerobot/v0.4.4/lerobot-dataset-v3)에 결정 시점마다 360 × 360 RGB 화면, 상태 411개와 명령·보고 21개를 저장합니다. 0.1초 동안 500 Hz로 읽은 팔 신호 50 × 8이 상태에 들어갑니다. [항목 순서](../../../examples/learning/features.py)를 따르며 보고는 원핫으로 표시합니다. 판정과 지시 결과는 `.build/demos/outcomes/`에 따로 둡니다. 다시 읽은 수치 전체와 원본 화소를 대조합니다. 텐서로 변환하기 전 오차와 PSNR은 `verification.json`에 남습니다.
3. [ACT](https://huggingface.co/docs/lerobot/v0.4.4/act)는 앞에서부터 25·50·100건을 각각 정규화해 학습합니다. 난수 시드 1729, 배치 8, 갱신 10,000회입니다. 현재 관측 하나로 다음 100개 명령을 예측하고 첫 명령만 실행합니다. 정답 명령은 환자 경계를 넘지 않습니다.

마지막 줄에 `--through practice`를 더하면 평가 직전에 멈춥니다. 연습 환자 10명에서 성공 수에서 해를 끼친 수를 뺀 값이 가장 큰 모델을 고릅니다. 같으면 해가 적은 쪽, 다시 같으면 시연이 적은 쪽을 택합니다. `selection.json`을 고정하고 평가 환자 18명은 한 번씩만 실행합니다. 평가 중단 시 자동 재시도하지 않습니다. 기준 정책은 같은 환자 구성의 [공개 결과](../../../benchmarks/laminotomy-2.json)를 사용하며 실행 장치와 코드 버전을 구분해 적습니다.

## 어떤 지시를 놓쳤나

`comparison.json`에서 성공·해로움·그 밖의 결과를 확인하세요. 지시가 적용된 횟수와 어긴 횟수를 함께 봅니다. `paired_practice`는 세 모델 모두 같은 지시를 적용할 상황까지 간 같은 환자만 셉니다. `100`은 25건 모델만, `111`은 세 모델 모두 어겼다는 뜻입니다. 지난 일을 기억해야 하는 행동이 100건에서도 무너지면 기억 부족을 의심할 수 있습니다. 이 비교만으로 원인을 확정할 수는 없습니다.

`./studio serve --evaluation .build/act`로 서버를 띄우고 [서버 주소](http://127.0.0.1:8780/evaluation)에 `replays.json`의 경로를 열면 처음 어긴 순간을 볼 수 있습니다. 같은 시각에 어긴 지시는 함께 표시합니다.

## 내 학습기로 실행하기

로컬 데이터셋을 읽거나 `from examples.learning.env import LaminotomyEnv`로 환경을 불러옵니다. `with LaminotomyEnv("practice") as env:` 안에서 `obs, info = env.reset(options={"index": 0})`으로 시작하고 `obs, reward, done, truncated, info = env.step(action)`으로 21개 값을 보냅니다. 마지막 관측의 검은 영상은 빈자리입니다. 시연·연습에서만 종료 시 성공 +1, 해로움 −1, 나머지 0의 보상을 받습니다. 평가·순위 시험에서는 항상 0이며 종료 이유만 받습니다.

**GPU를 공유할 때** [NVIDIA MPS 안내](https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html)에 따라 계산 중에 강제 종료하지 마세요. 다른 실행도 중단될 수 있습니다. 환경을 닫으면 `lesson`이 남은 계산을 끝내고 판정 없이 코드 20으로 종료됩니다. 입력을 닫고 30초가 지나도 종료되지 않을 때만 경고 후 강제 종료를 시도합니다.
