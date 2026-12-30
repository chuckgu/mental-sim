# 관측 시퀀스 읽기와 카메라 검산

하나의 시뮬레이션 시각에 RGB, 깊이, 조직 ID, 별도 CT 단면을 기록한다. 한 관측 묶음이 한 행에 해당한다. 동작 주기는 10 Hz다. 전체 실행은 초기 관측과 105회 결정 뒤 관측을 합쳐 106개다. 중간 시점을 생략한 시퀀스도 원래의 시각과 명령을 유지한다.

```bash
./studio run --case 005 --policy rig_access --lag-ms 100 --out run.json
./studio export run.json --sequence --out frames
./studio check-data frames --rays 512 --out camera-check.json
./studio cloud frames --tick 40 --stride 2 --out frame-0040.ply
```

## 모델 개발자의 입력

[단독 판독기](../../../drillbench/studio/recording.py)는 Python, NumPy와 OpenCV만 가져온다. 시뮬레이터, 원본 CT, MuJoCo와 CUDA가 없는 컴퓨터에서도 내보낸 폴더를 읽을 수 있다. 처음 열 때 프로젝트와 기록의 해시, 명령열·시각·자세 대응, 파일명을 점검한다. 영상을 읽을 때 각 파일의 해시와 픽셀 형식, 유효 깊이와 표면 ID의 대응을 점검한다.

```python
from drillbench.studio.recording import Recording, project, unproject

sequence = Recording("frames")
frame = sequence.at(40)
xyz, colors, surface_id = frame.points(stride=2)
uv, z = project(frame.info, xyz)
restored = unproject(frame.info, uv, z)

for item in sequence:
    print(item.tick, item.state["request"], item.state["command"], item.rgb.shape)
```

- `sequence.at(40)`은 결정 번호 40을 찾는다. `sequence[0]`은 내보낸 첫 프레임이다. `sequence.ticks`에서 포함 시점을 확인한다. 해당 프레임에 저장된 요청과 적용 명령은 그 시점까지 **마친** 구간에 속한다. 지연이 있으면 두 값이 다르다.
- `rgb`는 720×720×3, `uint8`, 빨강·초록·파랑 순서다. `depth_mm`는 `float32`이고 0은 결측이다. 원래 PNG는 16비트로 한 단위가 0.005 mm다. `tags`는 색상이 아닌 정수 클래스다. 0은 교점 없음, 23은 L4, 25는 절삭 표면, 91은 기구 끝, 92는 축이다. 전체 사전은 프레임의 `info["labels"]`에 있다.
- `valid`는 유효한 깊이 표본만 선택한다. 깊이와 클래스는 색소, 부유물, 기포 및 광학 처리를 적용하기 전 가장 가까운 삼각형 기준이다. 광학 처리 뒤 RGB에서 같은 조직을 알아볼 수 있는지는 별도의 문제다. `section`은 640×640×3으로 같은 시각의 단면이며 RGB와 픽셀 단위로 대응하지 않는다.
- `points`는 유효 픽셀마다 시험대 XYZ, RGB, ID를 반환한다. PLY는 little-endian 이진 파일로 XYZ는 mm 단위 32비트 실수, red·green·blue·label은 각각 부호 없는 8비트 정수다. 가공 형상이 포함되므로 내보낸 폴더의 `README.txt` 및 [출처](../../../NOTICE.md)를 함께 보관한다. 로컬 CT에서 만든 점군과 좌표도 민감한 데이터로 취급한다.

## 좌표계와 광선

픽셀 중심의 인덱스는 왼쪽 위가 (0, 0)이고 열·행 순서다. 카메라 좌표축은 오른쪽, 아래쪽, 전방이다. 깊이는 카메라 전방 좌표 Z다. `rotation`의 세 행은 시험대 좌표에서 표시한 카메라 단위축이다. 화면 중심에서 뺀 픽셀 오프셋을 `(x,y)`, 이미지 너비를 `W`라 하면 다음 식을 쓴다.

```text
r² = 4 (x² + y²) / W²
d  = (x (1+k r²)/f, y (1+k r²)/f, 1)
P  = origin_mm + Z (d @ rotation)
```

`f`는 `focal`, `k`는 `radial_k`이다. 시험대 좌표의 축은 오른쪽·머리 쪽·등 쪽이다. 원본 RAS 위치가 필요하면 프레임의 `fixture_to_ras`를 동차 좌표에 적용한다.

## 수치 시험

`check-data`는 명령열을 다시 실행해 전체 경로 보고서와 시점별 카메라 메타데이터를 비교한다. 이어 [별도의 CPU 계산](../../../drillbench/studio/camera_check.py)으로 배정된 광선마다 가장 가까운 삼각형을 찾는다. 표본의 절반은 영상 전체에서, 나머지는 표면 ID 경계, 절삭면과 기구에서 우선 추출한다. 중복이나 부족분은 전체 영상 무작위 표본으로 채운다. `--rays 0`은 광선 검사만 끈다.

[공개 예제 결과](../../../benchmarks/camera-check.json)는 CT 005, 100 ms 지연, 절삭 후 탐침 정책의 106개 시점에서 얻었다.

|검사|결과|
|---|---:|
|광선|54,272|
|두 계산 모두 교점이 있는 광선|45,245|
|교점 유무 불일치|0|
|첫 교점 분류 불일치|0|
|깊이 평균 절대 차이|0.001247 mm|
|깊이 최대 절대 차이|0.002510 mm|
|0.003 mm 초과|0|

0.003 mm는 깊이 양자화 간격의 절반과 별도 수치 여유 0.0005 mm를 더한 **출력 일치 검사값**이다. 실제 내시경이나 CT의 오차 한계로 사용할 수 없다. 같은 삼각형 모델을 다른 알고리즘으로 계산했다. 원본 형상의 해부학적 정확도, 조직 물성, 카메라 보정과 영상의 사실성은 검증 대상이 아니다. 이 경로에선 신경근·경막낭의 첫 교점이 없었다. 화면에 가려진 구조는 3D 상태와 단면에서 따로 확인한다.
