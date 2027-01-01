"""Convert one completed drillbench.demos/1 episode to a local ROS 2 MCAP."""

from argparse import ArgumentParser
from collections import Counter
from itertools import chain
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from mcap_ros2.writer import Writer

from examples.learning import records
from .messages import check_layout, command, history_depth, observation

# Standard .msg fields, including the dependencies normally supplied by ROS.
# See https://github.com/ros2/common_interfaces and ros2/rcl_interfaces.
STAMP = "builtin_interfaces/Time"
HEADER = "std_msgs/Header"
XYZ = "float64 x\nfloat64 y\nfloat64 z"
FIELDS = {
    STAMP: "int32 sec\nuint32 nanosec",
    HEADER: "builtin_interfaces/Time stamp\nstring frame_id",
    "geometry_msgs/Point": XYZ,
    "geometry_msgs/Vector3": XYZ,
    "geometry_msgs/Quaternion": "float64 x 0\nfloat64 y 0\nfloat64 z 0\nfloat64 w 1",
    "geometry_msgs/Pose": "Point position\nQuaternion orientation",
    "geometry_msgs/Wrench": "Vector3 force\nVector3 torque",
}
TYPES = {
    "std_msgs/msg/Bool": ("bool data",),
    "std_msgs/msg/Float64": ("float64 data",),
    "std_msgs/msg/String": ("string data",),
    "rosgraph_msgs/msg/Clock": ("builtin_interfaces/Time clock", STAMP),
    "sensor_msgs/msg/CompressedImage": (
        "std_msgs/Header header\nstring format\nuint8[] data",
        HEADER,
        STAMP,
    ),
    "geometry_msgs/msg/PointStamped": (
        "std_msgs/Header header\nPoint point",
        HEADER,
        STAMP,
        "geometry_msgs/Point",
    ),
    "geometry_msgs/msg/PoseStamped": (
        "std_msgs/Header header\nPose pose",
        HEADER,
        STAMP,
        "geometry_msgs/Pose",
        "geometry_msgs/Point",
        "geometry_msgs/Quaternion",
    ),
    "geometry_msgs/msg/WrenchStamped": (
        "std_msgs/Header header\nWrench wrench",
        HEADER,
        STAMP,
        "geometry_msgs/Wrench",
        "geometry_msgs/Vector3",
    ),
}


def definition(kind):
    main, *deps = TYPES[kind]
    return (
        main
        + "\n"
        + "".join("=" * 80 + f"\nMSG: {dep}\n{FIELDS[dep]}\n" for dep in deps)
    )


def qos(topic):
    # Standalone bags lack rosbag2 metadata. Jazzy reads their QoS as v8
    # numeric RMW enums. JSON is a YAML subset. The three 1s are KEEP_LAST,
    # RELIABLE and TRANSIENT_LOCAL, matching the live bridge.
    default = {"sec": 0, "nsec": 0}
    return json.dumps(
        [
            dict(
                history=1,
                depth=history_depth(topic),
                reliability=1,
                durability=1,
                deadline=default,
                lifespan=default,
                liveliness=0,
                liveliness_lease_duration=default,
                avoid_ros_namespace_conventions=False,
            )
        ]
    )


def _write(output, task, decisions):
    schemas = {}
    counts = Counter()
    with Writer(output) as writer:
        for i, (obs, action, image) in enumerate(decisions):
            for ns, topic, kind, body in chain(
                observation(task, i, obs, image), command(task, i, action)
            ):
                if kind not in schemas:
                    schemas[kind] = writer.register_msgdef(kind, definition(kind))
                schema = schemas[kind]
                if not counts[topic]:
                    # The ros2 profile requires this metadata. The 0.7 wrapper
                    # exposes no QoS argument. Declare each channel once.
                    writer._channel_ids[topic] = writer._writer.register_channel(
                        topic=topic,
                        message_encoding="cdr",
                        schema_id=schema.id,
                        metadata={"offered_qos_profiles": qos(topic)},
                    )
                writer.write_message(
                    topic,
                    schema,
                    body,
                    log_time=ns,
                    publish_time=ns,
                    sequence=counts[topic],
                )
                counts[topic] += 1
    return counts


def export(folder: Path, episode: str, destination: Path):
    spec = records.read_manifest(folder)
    if episode not in spec["episodes"] or spec["image_shape"] != [360, 360, 3]:
        raise ValueError("Select a listed episode with a 360 x 360 RGB image")
    check_layout(spec["task"], spec["arm"], spec["fps"])
    if destination.suffix != ".mcap":
        raise ValueError("Choose a new .mcap file")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish atomically without replacing another export or keeping a partial
    # bag if the demo reader finds a checksum, count or format error.
    with NamedTemporaryFile(dir=destination.parent) as temp:
        counts = _write(temp, spec["task"], records.decisions(folder, episode))
        temp.flush()
        destination.hardlink_to(temp.name)
    return counts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder containing manifest.json")
    parser.add_argument("episode", help="episode name from manifest.json, e.g. d01.2")
    parser.add_argument("output", type=Path, help="new .mcap file")
    args = parser.parse_args()
    try:
        counts = export(args.folder, args.episode, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"{args.output} ({counts.total()} messages, {len(counts)} topics)")


if __name__ == "__main__":
    main()
