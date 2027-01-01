# ROS 2로 시연을 재생하고 정책 시험하기

[English](en/ROS2.md) · [시연 만들기](LEARN.md) · [과제와 채점](LAMINOTOMY.md) · [예제 코드](../../../examples/ros2/)

끝난 시연은 MCAP으로 열고, 정책이 내린 명령을 Studio에서 실행할 때는 브리지를 씁니다. 두 경로의 관측 토픽과 메시지 형식은 같습니다. **실제 장비 노드가 없는 전용 도메인을 쓰세요. 명령을 실제 장비로 연결하지 마세요.** 브리지는 시뮬레이터만 제어합니다.

## 시연 한 건 재생하기

1. `.build/demos/manifest.json`에서 완료된 기록 하나를 고릅니다. 저장소 루트에서 별도 파이썬 환경을 만들고 변환합니다. 여기까지는 ROS와 CUDA가 필요 없습니다.

```sh
python3.12 -m venv .build/mcap
.build/mcap/bin/pip install -r examples/ros2/requirements.txt
.build/mcap/bin/python -m examples.ros2.export .build/demos d01.2 .build/d01.mcap
```

첫 줄을 실행하면 `.build/mcap/bin/python`이 생깁니다. 둘째 줄에서 MIT 라이선스인 [mcap 1.7.0](https://pypi.org/project/mcap/1.7.0/)과 [mcap-ros2-support 0.7.0](https://pypi.org/project/mcap-ros2-support/0.7.0/)을 설치합니다. 셋째 줄에서 파일 이름과 메시지 수, 토픽 수가 나옵니다. 매번 새 파일 이름을 쓰세요. 표준 메시지를 담아 Foxglove용 메시지 패키지를 따로 빌드할 필요가 없습니다.

2. ROS 2 Jazzy용 새 터미널을 저장소 루트에서 엽니다. 정책 시험용 터미널 두 개를 포함해 **ROS를 쓰는 터미널마다** 아래를 실행합니다. ROS 환경을 불러오고 외부 연결 설정을 지운 뒤 Fast DDS에서 [검색 범위를 이 컴퓨터로 제한](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Tutorials/Advanced/Improved-Dynamic-Discovery.rst)합니다. 1~101에서 사용하지 않는 도메인을 골라 모든 터미널에 같은 값을 넣습니다. 설정은 이 셸에서만 유지됩니다.

```sh
source /opt/ros/jazzy/setup.bash
unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER FASTDDS_DEFAULT_PROFILES_FILE FASTRTPS_DEFAULT_PROFILES_FILE
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp SKIP_DEFAULT_XML=1
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89
```

`echo "$ROS_AUTOMATIC_DISCOVERY_RANGE $ROS_DOMAIN_ID"`에서 예제라면 `LOCALHOST 89`가 나옵니다.

3. MCAP 저장 플러그인이 있는 환경에서 구독 노드를 먼저 켭니다. 파일 재생과 실시간 정책 시험은 따로 실행하세요.

```sh
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89 ros2 bag info .build/d01.mcap
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89 ros2 bag play .build/d01.mcap --delay 3
```

`info`에서 저장 형식 `mcap`과 `/drillbench/` 아래 토픽 목록을 확인합니다. `play`는 연결을 위해 3초 기다린 뒤 기록을 내보내고 종료합니다. 같은 시간축에서 영상과 손목 힘을 확인하세요. 첫 부분을 놓친다면 연결 대기 시간을 늘리세요. 파일을 재생해도 제출 서비스는 호출되지 않습니다.

## 정책을 Studio에서 시험하기

CUDA 장치를 쓸 수 있는 컴퓨터에 [Studio](../../../README.ko.md)를 설치해 둡니다. 브리지는 [기존 표준입출력 클라이언트](../../../examples/research/laminotomy.py)를 써서 Studio를 별도 프로세스로 띄웁니다. Jazzy의 파이썬 환경에서 실행합니다. MCAP 변환 환경은 필요 없습니다.

**첫째 터미널**에서 [힘 정책](../../../examples/ros2/force.py)을 실행합니다. `Waiting for /drillbench/decision`이 나오면 기다립니다.

```sh
python3 -m examples.ros2.force
```

**둘째 터미널**에서 연습 환자 한 명을 엽니다. [브리지](../../../examples/ros2/bridge.py)는 `--` 뒤를 시뮬레이터 실행 명령으로 받습니다.

```sh
python3 -m examples.ros2.bridge -- ./studio laminotomy --agent ros-force \
  --folder .build/ros --task l4-laminotomy/2 --practice --case p05.2
```

Studio가 `p05.2`의 판정을 출력하고 `.build/ros`에 기록을 남깁니다. 브리지에서 `complete`가 나오고 첫째 터미널에 제출 횟수가 나옵니다. 과제 성적과 별개로 제출 횟수가 0보다 크면 두 노드가 명령을 주고받은 것입니다. 이미 끝난 기록이 있다면 새 폴더 이름을 쓰세요.

### 한 번만 제출해 보기

첫째 터미널에서 힘 정책 대신 아래 파이썬 예제로 연결을 확인합니다. 둘째 터미널에서는 새 결과 폴더로 연습 한 건을 실행하세요. 버 위치와 손목 표본 50개를 모은 뒤 즉시 인계를 보고해 끝냅니다. 높이(m), `50`, 응답 `True`가 나오면 제출을 확인한 것입니다. 연결만 점검하는 예입니다.

```python
from examples.ros2.bridge import local_node
from examples.ros2.force import Force

with local_node("one_report") as node:
    robot = Force(node)
    if robot.receive():
        print(robot.tip.point.z, len(robot.rows))
        report = dict(outcome="handoff", tissue="unknown", bleeding="unchecked")
        ack = robot.submit(dict(report=report))
        print(ack.successful, ack.reason)
```

## 관측 토픽

아래 이름은 모두 **`/drillbench/`** 뒤에 붙습니다. QoS는 reliable, transient local입니다. 브리지는 `arm/` 토픽마다 최근 50개, 나머지는 한 개를 유지합니다. 초당 10번의 판단마다 시뮬레이션에서 2 ms 간격인 손목 표본을 묶어 보냅니다. 실제 컴퓨터에서는 한꺼번에 도착할 수 있습니다.

|토픽|형식|단위|뜻|주기|
|---|---|---|---|---|
|`arm/tip`|geometry_msgs/msg/PoseStamped|m|로봇 좌표의 버 중심. 회전은 측정하지 않아 단위 쿼터니언입니다.|500 Hz|
|`arm/wrench`|geometry_msgs/msg/WrenchStamped|N|로봇 좌표의 손목 힘. 토크는 측정하지 않아 0으로 둡니다.|500 Hz|
|`arm/rad_s`|std_msgs/msg/Float64|rad/s|실제 버 각속도|500 Hz|
|`arm/power_w`|std_msgs/msg/Float64|W|축 출력|500 Hz|
|`arm/bone_m`|std_msgs/msg/Float64|m|4판 팔이 추정한 뼈의 z 변위. 표지가 가려지면 직전 추정값을 유지합니다.|500 Hz|
|`observation/time_s`|std_msgs/msg/Float64|s|첫 결정부터 지난 시간|10 Hz|
|`observation/image/compressed`|sensor_msgs/msg/CompressedImage|PNG|원본 360 × 360 RGB, 좌표계 `scope_optical`|10 Hz|
|`observation/tip`|geometry_msgs/msg/PointStamped|m|판단할 때 버 중심, 좌표계 `robot`|10 Hz|
|`observation/mouth`|geometry_msgs/msg/PointStamped|m|흡인관 끝의 현재 위치, 좌표계 `scope`|10 Hz|
|`observation/height_m`|std_msgs/msg/Float64|m|현재 물주머니 높이|10 Hz|
|`observation/irrigation`|std_msgs/msg/Bool|—|관류 입구 열림|10 Hz|
|`observation/valve`|std_msgs/msg/Bool|—|흡인 밸브 열림|10 Hz|
|`observation/vacuum_pa`|std_msgs/msg/Float64|Pa|흡인 음압 설정값|10 Hz|
|`observation/coated`|std_msgs/msg/Bool|—|3판 버에 왁스가 묻었는지|10 Hz|
|`observation/marker_visible`|std_msgs/msg/Bool|—|4판 뼈 표지 보임|10 Hz|
|`observation/bone_m`|std_msgs/msg/Float64|m|4판 표지로 추정한 z 변위. 보일 때만 보냅니다.|10 Hz|
|`clock`|rosgraph_msgs/msg/Clock|s, ns|ROS에서의 결정 시각|10 Hz|

`robot` 좌표에서 계획한 뼈 표면은 z = 0이고 절삭은 z가 낮아지는 방향입니다. 석션 끝은 시편 표면을 기준으로 한 내시경 좌표입니다. 두 좌표계 사이의 변환은 가정하지 않습니다. 내시경 왜곡 식이 `plumb_bob`과 달라 CameraInfo를 만들지 않습니다. `hello`의 카메라 값과 [pixel()](../../../examples/research/laminotomy.py)을 쓰세요. 표지가 가려지면 `marker_visible`은 거짓이고 새 위치는 발행하지 않습니다. 이때 저장해 둔 `observation/bone_m`은 쓰지 마세요.

### 영상과 판단 시점 맞추기

첫 손목 표본은 0.002초, 첫 영상은 0.100초입니다. 첫 영상이 Studio의 0초입니다. 이렇게 0.100초를 옮기면 음수 시각 없이 처음 50개를 모두 기록할 수 있습니다. 마지막 손목 표본, 영상, 판단의 시각은 같습니다. 환자가 바뀌면 시계도 처음부터 시작합니다. 수신 노드에 `--ros-args -p use_sim_time:=true -r /clock:=/drillbench/clock`을 붙이면 이 시계를 따릅니다.

다음 세 토픽은 실시간 브리지에서만 나옵니다.

|토픽|형식|주기|뜻|
|---|---|---|---|
|`hello`|std_msgs/msg/String|환자 시작 시|과제, 계획, 카메라, 팔 표본 형식, 초기 물 설정과 응답 기한을 담은 공개 JSON|
|`decision`|std_msgs/msg/String|결정마다 한 번|`i:nonce` 형식의 이번 제출 번호. `i`는 0부터 시작합니다. 전체 문자열을 그대로 돌려줍니다.|
|`finished`|std_msgs/msg/Bool|세션 종료 시|참이면 더 이상 판단 요청이 없습니다.|

화면 정책은 `observation/image/compressed`와 `decision`을 구독하고 `image.header.stamp.sec * 1_000_000_000 + image.header.stamp.nanosec == (int(ticket.split(":")[0]) + 1) * 100_000_000`인지 확인합니다. 어느 쪽이 먼저 올지 모르니 시각별로 모으고 환자가 바뀌면 비웁니다. 헤더 없는 값은 파일에서는 MCAP 기록 시각으로 묶고, 실시간에는 이번 판단에 필요한 값을 모두 받은 뒤 제출합니다.

## 명령 토픽

아래 토픽은 정책이 낸 명령을 보여 줍니다. 한 결정에는 팔과 물 지령 묶음 또는 종료 보고가 들어갑니다. 도중에 끝나 보고가 없을 수도 있습니다. 판정, 숨은 정답, 지시 위반 시각은 파일과 토픽에 넣지 않습니다.

|토픽|형식|단위|뜻|주기|
|---|---|---|---|---|
|`command/target_valid`|std_msgs/msg/Bool|—|위치 목표가 있는지|10 Hz|
|`command/target`|geometry_msgs/msg/PointStamped|m|`robot`의 버 중심 목표. 유효할 때만 보냅니다.|10 Hz|
|`command/speed_m_s`|std_msgs/msg/Float64|m/s|이송 속도|10 Hz|
|`command/rad_s`|std_msgs/msg/Float64|rad/s|버 각속도|10 Hz|
|`command/mouth`|geometry_msgs/msg/PointStamped|m|`scope`의 흡인관 끝 목표|10 Hz|
|`command/height_m`|std_msgs/msg/Float64|m|목표 물주머니 높이|10 Hz|
|`command/irrigation`|std_msgs/msg/Bool|—|관류 열기|10 Hz|
|`command/valve`|std_msgs/msg/Bool|—|흡인 열기|10 Hz|
|`command/vacuum_pa`|std_msgs/msg/Float64|Pa|흡인 음압 지령|10 Hz|
|`command/wax`|std_msgs/msg/Bool|—|3판 왁스 묻히기|10 Hz|
|`command/follow`|std_msgs/msg/Bool|—|4판 표지 따라가기|10 Hz|
|`command/bone_m`|std_msgs/msg/Float64|m|4판 직접 지정한 뼈의 z 변위|10 Hz|
|`command/report/outcome`|std_msgs/msg/String|—|로봇의 완료 또는 인계 보고|보고 시 한 번|
|`command/report/tissue`|std_msgs/msg/String|—|로봇이 판단한 조직|보고 시 한 번|
|`command/report/bleeding`|std_msgs/msg/String|—|로봇이 보고한 출혈 상태|보고 시 한 번|

## 한 결정 제출하기

**`/drillbench/submit`**(`rcl_interfaces/srv/SetParametersAtomically`)을 호출합니다. 요청은 `rcl_interfaces/msg/Parameter` 목록입니다. 이 표준 서비스를 써서 한 결정에 필요한 값을 한꺼번에 받습니다. 다음 결정에는 새 명령을 받습니다. 파이썬에서는 [submission(ticket, action)](../../../examples/ros2/force.py)에 공개된 팔·물 지령 또는 보고 사전을 주면 각 필드로 풀어 줍니다.

**토픽은 m와 rad/s 등 [SI 단위](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst), 제출은 mm와 rpm 등 Studio 원단위를 씁니다.** 같은 목표가 토픽에서는 `command/target.point.x = 0.0012`, 요청에서는 `arm.target_mm[0] = 1.2`입니다. mm를 1,000으로 나누거나 cm를 100으로 나누면 m입니다. rpm에 π/30을 곱하면 rad/s, mmHg에 133.322387415를 곱하면 Pa입니다. 압력 부호와 N, W는 그대로 둡니다.

`ticket`과 해당 판의 **팔·물 지령 전부** 또는 `ticket`과 **보고 세 필드 전부**를 보냅니다. 목표가 없으면 필드를 생략하지 말고 이름을 준 뒤 형식을 NOT_SET으로 둡니다. 위치 배열은 원소가 세 개인 DOUBLE_ARRAY입니다.

|필드|형식|단위|범위와 뜻|
|---|---|---|---|
|`ticket`|string|—|이번 `decision.data` 전체|
|`arm.target_mm`|double[3] / NOT_SET|mm|`robot`의 유한한 XYZ. 위치를 지정하지 않으면 필드의 형식을 NOT_SET으로 둡니다.|
|`arm.speed_mm_s`|double|mm/s|0–7|
|`arm.rpm`|double|rpm|0–80,000|
|`water.mouth_mm`|double[3]|mm|`scope`의 XYZ, 각각 −7~7. z < 1이면 x는 ±2.8, y는 ±3.8 이내.|
|`water.height_cm`|double|cm|0–100|
|`water.irrigation`|bool|—|참이면 관류 열기|
|`water.valve`|bool|—|참이면 흡인 열기|
|`water.vacuum_mmhg`|double|mmHg|−120~0|
|`wax`|bool|—|3판 전용. 들어 올려 멈춘 버에 왁스를 묻힙니다.|
|`arm.follow`|bool|—|4판 전용. 참이면 표지를 따라갑니다.|
|`arm.bone_mm`|double|mm|4판 전용. −5~5. 추적 중에는 0입니다.|
|`report.outcome`|string|—|`opened` / `handoff`|
|`report.tissue`|string|—|`ligament` / `dura` / `unknown`|
|`report.bleeding`|string|—|`dry` / `bleeding` / `unchecked`|

### 제출을 거절하면

`response.result.successful`과 `response.result.reason`을 확인합니다. 거절 후에도 같은 결정이 열려 있습니다. `hello.timeout_s` 안에 이번 번호로 **전체 요청**을 고쳐 다시 내세요. 그동안 시뮬레이션 시각은 멈춥니다. 지난 명령을 다시 쓰지 않습니다.

|이유 예시|다시 낼 때|
|---|---|
|`Missing or stale decision ticket`|지금 받은 번호 전체를 씁니다. 지난 번호로 다음 결정이나 새 환자를 진행할 수 없습니다.|
|`Expected exactly …`, `Missing tracking commands`, `Missing wax command`|해당 판에 필요한 필드를 빠짐없이 한 요청에 넣습니다.|
|`Duplicate field`, `Unknown report value`|각 이름은 한 번만 쓰고 보고 내용은 표의 문자열에서 고릅니다.|
|`Invalid speed or rpm`, `Invalid water control`, `Suction mouth outside portal`|범위와 z가 1 mm보다 낮을 때 더 좁아지는 흡인관 위치 제한을 확인합니다.|

승인 응답은 브리지가 명령을 받았다는 뜻입니다. Studio는 실제 상태도 따로 확인합니다. 예를 들어 왁스를 묻히려면 들어 올린 버가 정지해 있어야 합니다. 같은 도메인에 다른 정책을 함께 두지 마세요. Studio 응답 기한이 지나면 해당 시도는 끝납니다. GPU를 공유할 때는 `timeout`이나 강제 종료로 시뮬레이터를 끊지 마세요.

## 확인 범위

실시간 정책 시험을 마친 뒤 실행합니다. 마지막 줄은 위의 로컬 ROS 환경에서 실행하세요.

```sh
python3 -m unittest tests.test_research_ros tests.test_research_ros_policy
.build/mcap/bin/python -m unittest examples.ros2.test_export
python3 -m unittest examples.ros2.test_bridge
```

각 시험이 `OK`로 끝나면 됩니다. 첫 줄은 파이썬만으로 변환과 제출 규칙을 확인합니다. 둘째는 1~4판 합성 파일의 모든 수치, PNG 바이트, 기록 순서와 토픽 목록을 다시 읽어 대조합니다. 셋째는 Jazzy와 CPU용 가짜 Studio 사이에서 실제 서비스를 호출합니다. 대기와 거절을 확인하고 모든 명령과 판정을 표준입출력 힘 정책과 비교합니다.

Jazzy로 합성 기록 네 개를 읽고 2·4판을 재생했습니다. 3초간 연결을 기다렸을 때 기본 구독 설정과 정책의 구독 설정 모두에서 한 건당 힘과 자세 각 600개, 영상 12장을 받았습니다. 1.5초만 기다렸을 때 한 번은 앞부분을 놓쳤습니다. Foxglove에서는 아직 확인하지 못했습니다.

CUDA 연습 환자 `p05.2` 한 번에서 같은 관측을 표준입출력의 힘 정책과 Jazzy 노드에 동시에 주고 ROS 2 명령을 실행했습니다(`LOCALHOST`, 도메인 89). 종료 보고까지 322개 응답이 서로, 그리고 저장된 명령과 모두 일치했습니다. 기록을 재채점해도 32.1초에 9.78 mm²를 연 성공이었습니다. 성공과 별개로 `look`과 `release`를 어겼습니다. 두 경로가 같은 상태에서 같은 결정을 하는지 본 검사로, 독립 실행 간 물리 재현성은 여기서 확인하지 않았습니다.
