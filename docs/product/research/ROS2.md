# ROS 2로 시연 보기

[English](en/ROS2.md) · [시연 만들기](LEARN.md) · [예제](../../../examples/ros2/)

## ROS 없이 한 건 내보내기

`.build/demos/manifest.json`에서 끝난 기록 하나를 고릅니다. 저장소 루트에서 별도 환경에 MIT 라이선스인 [MCAP](https://pypi.org/project/mcap/1.7.0/)과 [ROS 2 작성기](https://pypi.org/project/mcap-ros2-support/0.7.0/)를 설치합니다. 새 파일 이름을 지정하세요.

```sh
python3.12 -m venv .build/mcap
.build/mcap/bin/python -m pip install -r examples/ros2/requirements.txt
.build/mcap/bin/python -m examples.ros2.export .build/demos d01.2 .build/d01.mcap
```

Foxglove에서 열거나 MCAP 플러그인이 설치된 ROS 2 Jazzy에서 재생합니다. 새 터미널에서 [검색 범위를 이 컴퓨터로 제한](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Tutorials/Advanced/Improved-Dynamic-Discovery.rst)하고 장비 노드가 없는 전용 도메인을 씁니다. 모든 토픽은 `/drillbench/` 아래에 둡니다. 명령을 실제 장비에 연결하지 마세요.

```sh
source /opt/ros/jazzy/setup.bash
unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89 ros2 bag play .build/d01.mcap
```

* `arm/tip`(PoseStamped)과 `arm/wrench`(WrenchStamped)는 `robot` 좌표의 버 중심과 손목 힘을 500 Hz로 담습니다. 자세와 토크는 측정하지 않아 단위 쿼터니언과 0으로 둡니다. [REP 103](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst)에 따라 mm÷1000 또는 cm÷100은 m, rpm×π/30은 rad/s, mmHg×133.322387415는 부호를 유지한 Pa입니다. N과 W는 그대로입니다.
* `observation/image/compressed`는 10 Hz PNG 원본입니다. 왜곡 식이 `plumb_bob`과 달라 CameraInfo는 생략했습니다. 흡인관 끝은 `scope` 좌표입니다. 4판에서 `observation/bone_m`을 쓰기 전 `observation/marker_visible`을 보세요. 500 Hz `arm/bone_m`은 팔의 추정값입니다.
* 손목 표본 50개를 담기 위해 `clock`과 메시지 시각에서 첫 판단을 0.100초에 둡니다. `observation/time_s`는 0초에서 시작합니다. `command/`에는 정책이 내린 명령과 보고만 넣고 정답, 판정, 지시 위반 시각은 빼 둡니다.

합성 기록의 수치와 PNG 바이트를 다시 읽어 대조하고 2·4판을 Jazzy로 재생했습니다. Foxglove는 설치돼 있지 않아 확인하지 못했습니다.
