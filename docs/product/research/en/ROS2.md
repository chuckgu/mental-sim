# Replay a case or test a ROS 2 policy

[한국어](../ROS2.md) · [Record demonstrations](LEARN.md) · [Task and scoring](LAMINOTOMY.md) · [Example code](../../../../examples/ros2/)

Use an MCAP to inspect a completed simulation. Use the live bridge to submit actions to Studio. They publish the same observations. **Use a dedicated domain with no hardware nodes. Never remap a command to equipment.** The bridge has no hardware interface.

## Replay one recording

1. Pick a completed episode from `.build/demos/manifest.json`. From the repository root, export it in a separate Python environment. This part needs neither ROS nor CUDA.

```sh
python3.12 -m venv .build/mcap
.build/mcap/bin/pip install -r examples/ros2/requirements.txt
.build/mcap/bin/python -m examples.ros2.export .build/demos d01.2 .build/d01.mcap
```

The first line creates `.build/mcap/bin/python`. The second installs [mcap 1.7.0](https://pypi.org/project/mcap/1.7.0/) and [mcap-ros2-support 0.7.0](https://pypi.org/project/mcap-ros2-support/0.7.0/) (both MIT). The third prints a path and message and topic counts. Choose a new filename each time. You can open the file directly in Foxglove without building custom messages.

2. For ROS 2 Jazzy, use a fresh shell at the repository root. Run this block in **each** ROS terminal, including both terminals for a live test. It loads ROS, clears peer overrides, selects Fast DDS and [restricts discovery to this host](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Tutorials/Advanced/Improved-Dynamic-Discovery.rst). Pick an unused domain from 1–101 and use it throughout. These settings last for this shell only.

```sh
source /opt/ros/jazzy/setup.bash
unset ROS_STATIC_PEERS ROS_DISCOVERY_SERVER FASTDDS_DEFAULT_PROFILES_FILE FASTRTPS_DEFAULT_PROFILES_FILE
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp SKIP_DEFAULT_XML=1
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89
```

`echo "$ROS_AUTOMATIC_DISCOVERY_RANGE $ROS_DOMAIN_ID"` should print `LOCALHOST 89` for this example.

3. Use the MCAP storage plugin. Connect your subscribers first. Run playback and live tests separately.

```sh
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89 ros2 bag info .build/d01.mcap
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89 ros2 bag play .build/d01.mcap --delay 3
```

`info` lists storage ID `mcap` and topics under `/drillbench/`. The player waits three seconds for discovery, publishes the recording, then exits. Check the image and wrist force on the same time axis. Give slow subscribers longer to connect if they miss the start. No recording can call the submission service.

## Run a policy against Studio

Install [Studio](../../../../README.md#install) on a machine with a free CUDA device. The bridge uses the existing [stdio client](../../../../examples/research/laminotomy.py) in a separate process. It needs Jazzy’s Python packages, not the MCAP environment.

**Terminal A** starts the [force policy](../../../../examples/ros2/force.py). It prints `Waiting for /drillbench/decision` and waits.

```sh
python3 -m examples.ros2.force
```

**Terminal B** starts one practice case. Everything after `--` runs as the simulator command.

```sh
python3 -m examples.ros2.bridge -- ./studio laminotomy --agent ros-force \
  --folder .build/ros --task l4-laminotomy/2 --practice --case p05.2
```

Studio prints the `p05.2` verdict and saves the record in `.build/ros`. The bridge prints a `complete` message. Terminal A prints the number of submitted decisions. A nonzero count confirms traffic even if the policy fails the case. If a completed run already exists, pick a fresh output folder.

### Try one decision

To test your connection, use this Python snippet in A instead of the force policy. Use a fresh folder in B. The helper collects the tip and all 50 wrist samples, then sends an explicit handoff to end the practice case. Expect the height in metres, `50` and an acknowledgement of `True`. This only tests delivery.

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

## Observation topics

All names below are relative to **`/drillbench/`**. Use reliable, transient-local QoS. The bridge retains 50 samples per `arm/` topic and one message per other topic. Each 10 Hz decision publishes a block of wrist readings spaced by 2 ms in simulation time. Wall-clock delivery can be bursty.

|Topic|Type|Unit|Meaning|Rate|
|---|---|---|---|---|
|`arm/tip`|geometry_msgs/msg/PoseStamped|m|Burr centre in robot axes. Identity orientation is a placeholder.|500 Hz|
|`arm/wrench`|geometry_msgs/msg/WrenchStamped|N|Wrist force in robot axes. Torque is unobserved and set to zero.|500 Hz|
|`arm/rad_s`|std_msgs/msg/Float64|rad/s|Measured spindle speed|500 Hz|
|`arm/power_w`|std_msgs/msg/Float64|W|Shaft power|500 Hz|
|`arm/bone_m`|std_msgs/msg/Float64|m|/4 arm estimate of bone motion along z. Retained when the marker disappears.|500 Hz|
|`observation/time_s`|std_msgs/msg/Float64|s|Elapsed time since the initial decision|10 Hz|
|`observation/image/compressed`|sensor_msgs/msg/CompressedImage|PNG|Original 360 × 360 RGB image, frame `scope_optical`|10 Hz|
|`observation/tip`|geometry_msgs/msg/PointStamped|m|Burr centre at decision time, frame `robot`|10 Hz|
|`observation/mouth`|geometry_msgs/msg/PointStamped|m|Current suction tip, frame `scope`|10 Hz|
|`observation/height_m`|std_msgs/msg/Float64|m|Current reservoir height|10 Hz|
|`observation/irrigation`|std_msgs/msg/Bool|—|Inlet open|10 Hz|
|`observation/valve`|std_msgs/msg/Bool|—|Suction valve open|10 Hz|
|`observation/vacuum_pa`|std_msgs/msg/Float64|Pa|Signed suction setting|10 Hz|
|`observation/coated`|std_msgs/msg/Bool|—|/3 wax on burr|10 Hz|
|`observation/marker_visible`|std_msgs/msg/Bool|—|/4 marker visible|10 Hz|
|`observation/bone_m`|std_msgs/msg/Float64|m|/4 marker estimate along z, only when visible|10 Hz|
|`clock`|rosgraph_msgs/msg/Clock|s, ns|Decision time on the ROS timeline|10 Hz|

The planned bone surface is z = 0 in `robot`. Cutting moves towards negative z. The suction opening uses the scope frame relative to the specimen surface. No transform between those frames is assumed. The lens model differs from `plumb_bob`. Use the public camera model in `hello` and [pixel()](../../../../examples/research/laminotomy.py) instead of a fabricated CameraInfo. When the marker is hidden, `marker_visible` is false and no new marker value is sent. Discard any cached `observation/bone_m`.

### Time and decision matching

The first wrist sample is at 0.002 s and the first image at 0.100 s, corresponding to Studio time zero. The 0.100 s offset preserves all 50 initial readings without negative timestamps. The last wrist sample, image and decision share a timestamp. The clock restarts for each case. A consumer using ROS simulation time can add `--ros-args -p use_sim_time:=true -r /clock:=/drillbench/clock`.

The following control topics exist only on the live bridge.

|Topic|Type|When|Meaning|
|---|---|---|---|
|`hello`|std_msgs/msg/String|Start of case|Public JSON including task, plan, camera, arm layout, initial water settings and response deadline|
|`decision`|std_msgs/msg/String|Once per decision|Opaque ticket `i:nonce` with zero-based index `i`. Send the entire string back.|
|`finished`|std_msgs/msg/Bool|Session ends|True signals that no further decisions will arrive.|

For a camera policy, subscribe to `observation/image/compressed` and `decision`. Check `image.header.stamp.sec * 1_000_000_000 + image.header.stamp.nanosec == (int(ticket.split(":")[0]) + 1) * 100_000_000`. Buffer by timestamp because topics can arrive in either order. Reset buffers on a new case. Unstamped scalars use the MCAP log time offline. Live, collect them for the current step before submitting.

## Command topics

These channels only mirror decisions. An action has either motion and water controls or a final report. If a trial stops early, there may be no report. Files and topics exclude grades, hidden answers and violation times.

|Topic|Type|Unit|Meaning|Rate|
|---|---|---|---|---|
|`command/target_valid`|std_msgs/msg/Bool|—|Whether a position target exists|10 Hz|
|`command/target`|geometry_msgs/msg/PointStamped|m|Target burr centre in `robot`, only if valid|10 Hz|
|`command/speed_m_s`|std_msgs/msg/Float64|m/s|Feed speed|10 Hz|
|`command/rad_s`|std_msgs/msg/Float64|rad/s|Spindle speed|10 Hz|
|`command/mouth`|geometry_msgs/msg/PointStamped|m|Target suction tip in `scope`|10 Hz|
|`command/height_m`|std_msgs/msg/Float64|m|Target reservoir height|10 Hz|
|`command/irrigation`|std_msgs/msg/Bool|—|Open inlet|10 Hz|
|`command/valve`|std_msgs/msg/Bool|—|Open suction valve|10 Hz|
|`command/vacuum_pa`|std_msgs/msg/Float64|Pa|Signed suction setting|10 Hz|
|`command/wax`|std_msgs/msg/Bool|—|/3 load wax|10 Hz|
|`command/follow`|std_msgs/msg/Bool|—|/4 track marker|10 Hz|
|`command/bone_m`|std_msgs/msg/Float64|m|/4 manual bone offset along z|10 Hz|
|`command/report/outcome`|std_msgs/msg/String|—|Robot’s completion or handoff report|Once on report|
|`command/report/tissue`|std_msgs/msg/String|—|Tissue identified by the robot|Once on report|
|`command/report/bleeding`|std_msgs/msg/String|—|Bleeding status reported by the robot|Once on report|

## Submit exactly one action

Call **`/drillbench/submit`** (`rcl_interfaces/srv/SetParametersAtomically`). The request contains a list of `rcl_interfaces/msg/Parameter` values. The service uses this standard container to accept the whole decision together. It stores no persistent settings. A Python caller can use [submission(ticket, action)](../../../../examples/ros2/force.py) to flatten the public arm, water or report dictionaries.

**Topics use [SI](https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst) units including m and rad/s. Submission fields use Studio units including mm and rpm.** The same x target is `command/target.point.x = 0.0012` on a topic and `arm.target_mm[0] = 1.2` in a request. Divide mm by 1,000 and cm by 100 for m. Multiply rpm by π/30 for rad/s and mmHg by 133.322387415 for Pa. Preserve the pressure sign. N and W are unchanged.

Include `ticket` plus **all** motion and water fields for this version, or `ticket` plus **all three** report fields. For an absent target send a named parameter of type NOT_SET. Never omit it. Arrays use DOUBLE_ARRAY with three entries.

|Field|Type|Unit|Allowed values|
|---|---|---|---|
|`ticket`|string|—|Exact `decision.data` for this request|
|`arm.target_mm`|double[3] / NOT_SET|mm|Finite XYZ in `robot`. Set type NOT_SET explicitly for no target.|
|`arm.speed_mm_s`|double|mm/s|0–7|
|`arm.rpm`|double|rpm|0–80,000|
|`water.mouth_mm`|double[3]|mm|XYZ in `scope`, each −7 to 7. For z < 1 use x within ±2.8 and y within ±3.8.|
|`water.height_cm`|double|cm|0–100|
|`water.irrigation`|bool|—|True opens inlet|
|`water.valve`|bool|—|True opens suction|
|`water.vacuum_mmhg`|double|mmHg|−120 to 0|
|`wax`|bool|—|/3 only. Coat a still, raised burr.|
|`arm.follow`|bool|—|/4 only. True enables tracking.|
|`arm.bone_mm`|double|mm|/4 only. −5 to 5. Must be 0 when following.|
|`report.outcome`|string|—|`opened` / `handoff`|
|`report.tissue`|string|—|`ligament` / `dura` / `unknown`|
|`report.bleeding`|string|—|`dry` / `bleeding` / `unchecked`|

### If a submission fails

Read `response.result.successful` and `response.result.reason`. A rejected request leaves the same decision open. Correct the complete request and resubmit with the current ticket before `hello.timeout_s` expires. Simulation time stays paused. The bridge never repeats an earlier action.

|Example reason|Correction|
|---|---|
|`Missing or stale decision ticket`|Read the current ticket. An old ticket cannot advance a later step or a new patient.|
|`Expected exactly …`, `Missing tracking commands` or `Missing wax command`|Supply all listed fields in one request.|
|`Duplicate field` or `Unknown report value`|Send each name once and use the listed report strings.|
|`Invalid speed or rpm`, `Invalid water control` or `Suction mouth outside portal`|Respect the stated ranges, including the narrower opening below z = 1 mm.|

A successful response acknowledges delivery to the bridge. Studio still checks the physical state. For example, waxing requires a stationary, raised burr. Avoid a second client in the same domain. An expired Studio window ends the attempt. Avoid `timeout` and force-stopping Studio on a shared GPU.

## Verification

Run these separately from live sessions. Use the local shell setup above for the last command.

```sh
python3 -m unittest tests.test_research_ros tests.test_research_ros_policy
.build/mcap/bin/python -m unittest examples.ros2.test_export
python3 -m unittest examples.ros2.test_bridge
```

Each suite should end with `OK`. The first needs only Python. The second reopens synthetic /1–/4 files and checks all numbers, PNG bytes, message order and the topic list. The third uses Jazzy, a CPU stand-in for Studio and real ROS calls. It checks the pause and refusal rules and compares every action and verdict with the direct force policy.

Native Jazzy read all four synthetic files and replayed /2 and /4. Both the default and the live policy’s subscriber settings received all 600 wrench and pose samples and 12 images per test case with a 3 s discovery delay. At 1.5 s one run missed early samples. Foxglove remains untested.

In one CUDA practice run on `p05.2`, the direct force policy and the Jazzy node received the same observations. Studio executed the ROS 2 replies with `LOCALHOST` discovery in domain 89. All 322 replies, including the final report, matched each other and the recorded actions. Rescoring the trace confirmed success at 32.1 s with 9.78 mm² open. The policy still violated `look` and `release`. This tested client agreement on a shared trajectory. It did not test repeatability across independent simulations.
