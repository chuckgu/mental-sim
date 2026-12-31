# A demonstration in ROS 2

[한국어](../ROS2.md) · [Record demonstrations](LEARN.md) · [Example](../../../../examples/ros2/)

## Export one episode without ROS

Choose a completed ID from `.build/demos/manifest.json`. From the repository root, use a separate environment for the MIT-licensed [MCAP](https://pypi.org/project/mcap/1.7.0/) and [ROS 2 writer](https://pypi.org/project/mcap-ros2-support/0.7.0/). The output must be a new local file.

```sh
python3.12 -m venv .build/mcap
.build/mcap/bin/python -m pip install -r examples/ros2/requirements.txt
.build/mcap/bin/python -m examples.ros2.export .build/demos d01.2 .build/d01.mcap
```

Open the file in Foxglove or replay it in a fresh ROS 2 Jazzy shell with MCAP support. Use [local discovery](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Tutorials/Advanced/Improved-Dynamic-Discovery.rst) and a dedicated domain without hardware nodes. Keep topics under `/drillbench/`. Do not remap commands to equipment.

```sh
source /opt/ros/jazzy/setup.bash
unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89 ros2 bag play .build/d01.mcap
```

* `arm/tip` (PoseStamped) and `arm/wrench` (WrenchStamped) carry 500 Hz burr centres and wrist forces in `robot` axes. Identity orientation and zero torque are placeholders. [REP 103](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst) units use mm/1000 or cm/100 for m, rpm × π/30 for rad/s, mmHg × 133.322387415 for signed Pa, N and W unchanged.
* `observation/image/compressed` preserves the original 10 Hz PNG. The scope distortion differs from `plumb_bob`, so there is no CameraInfo. The suction mouth is in `scope` coordinates. In /4 check `observation/marker_visible` before using `observation/bone_m`. The 500 Hz `arm/bone_m` is the arm’s estimate.
* `clock` and message stamps start the first decision at 0.100 s to fit 50 wrist samples. `observation/time_s` starts at zero. `command/` contains the policy’s actions and its own report. No answer key, scores or violation times are exported.

Checked byte-for-byte PNG recovery and numeric readback on synthetic records and replayed /2 and /4 in Jazzy. Foxglove was unavailable.
