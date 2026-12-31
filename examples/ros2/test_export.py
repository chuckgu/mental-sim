"""Read back every field with the official MCAP reader. No ROS installation."""

from collections import Counter
import json
import math
from pathlib import Path
import tempfile
import unittest

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from examples.learning import records
from examples.ros2.export import export
from tests.test_research_ros import frame, manifest


def fixture(folder, version, steps=12, *, report=True, change=None):
    spec = manifest(version)
    (name,) = spec["episodes"]
    records.prepare(folder, spec)
    with records.writer(folder, name) as add:
        for i in range(steps):
            obs, act, png = frame(version, i)
            if i == steps - 1 and report:
                act = dict(
                    report=dict(outcome="handoff", tissue="dura", bleeding="unchecked")
                )
            if change:
                change(i, obs, act)
            add(obs, act, png)
    records.receipt(
        folder,
        name,
        steps,
        dict(verdict="never_export_this", directives={"release": 1.2}),
    )
    return name


def xyz(p):
    return p.x, p.y, p.z


class Export(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.path = self.folder / "result.mcap"

    def read(self):
        data = {}
        seq = Counter()
        last = 0
        with self.path.open("rb") as src:
            reader = make_reader(
                src, validate_crcs=True, decoder_factories=[DecoderFactory()]
            )
            self.assertEqual(reader.get_header().profile, "ros2")
            self.assertEqual(list(reader.iter_metadata()), [])
            self.assertEqual(list(reader.iter_attachments()), [])
            for schema, channel, msg, body in reader.iter_decoded_messages(
                log_time_order=False
            ):
                topic = channel.topic
                self.assertTrue(topic.startswith("/drillbench/"))
                self.assertEqual(schema.encoding, "ros2msg")
                self.assertEqual(channel.message_encoding, "cdr")
                (profile,) = json.loads(channel.metadata["offered_qos_profiles"])
                self.assertEqual(profile["durability"], 1)
                self.assertEqual(profile["reliability"], 1)
                self.assertEqual(
                    profile["depth"], 50 if topic.startswith("/drillbench/arm/") else 1
                )
                self.assertEqual(msg.sequence, seq[topic])
                seq[topic] += 1
                self.assertGreaterEqual(msg.log_time, last)
                last = msg.log_time
                self.assertEqual(msg.publish_time, last)
                if hasattr(body, "header"):
                    self.stamp(body.header.stamp, last)
                self.assertNotIn((last, topic), data)
                data[last, topic] = schema.name, body
        self.assertEqual(len(data), reader.get_summary().statistics.message_count)
        return data

    def stamp(self, stamp, ns):
        self.assertEqual(stamp.sec * 1_000_000_000 + stamp.nanosec, ns)

    def equal(self, a, b):
        self.assertTrue(math.isclose(a, b, rel_tol=2e-15, abs_tol=1e-15), (a, b))

    def check(self, version, report):
        name = fixture(self.folder, version, report=report)
        export(self.folder, name, self.path)
        data = self.read()

        def pop(topic, typ):
            actual, body = data.pop((at, "/drillbench/" + topic))
            self.assertEqual(actual, typ)
            return body

        def number(topic, expected):
            self.equal(pop(topic, "std_msgs/msg/Float64").data, expected)

        def flag(topic, expected):
            self.assertIs(pop(topic, "std_msgs/msg/Bool").data, expected)

        def point(topic, expected, frame):
            body = pop(topic, "geometry_msgs/msg/PointStamped")
            self.assertEqual(body.header.frame_id, frame)
            for m, mm in zip(xyz(body.point), expected, strict=True):
                self.equal(m * 1000, mm)

        def water(prefix, obj):
            point(prefix + "mouth", obj["mouth_mm"], "scope")
            number(prefix + "height_m", obj["height_cm"] * 0.01)
            number(prefix + "vacuum_pa", 133.322387415 * obj["vacuum_mmhg"])
            for key in ("irrigation", "valve"):
                flag(prefix + key, obj[key])

        at = 0
        for obs, act, png in records.decisions(self.folder, name):
            for row in obs["arm"]:
                at += 2_000_000
                pose = pop("arm/tip", "geometry_msgs/msg/PoseStamped")
                self.assertEqual(pose.header.frame_id, "robot")
                for m, mm in zip(xyz(pose.pose.position), row[:3], strict=True):
                    self.equal(m * 1000, mm)
                q = pose.pose.orientation
                self.assertEqual((*xyz(q), q.w), (0, 0, 0, 1))
                wrench = pop("arm/wrench", "geometry_msgs/msg/WrenchStamped")
                self.assertEqual(wrench.header.frame_id, "robot")
                self.assertEqual(xyz(wrench.wrench.force), tuple(row[3:6]))
                self.assertEqual(xyz(wrench.wrench.torque), (0, 0, 0))
                number("arm/rad_s", row[6] * math.tau / 60)
                number("arm/power_w", row[7])
                if version == 4:
                    number("arm/bone_m", row[8] * 0.001)
            self.stamp(pop("clock", "rosgraph_msgs/msg/Clock").clock, at)
            image = pop(
                "observation/image/compressed", "sensor_msgs/msg/CompressedImage"
            )
            self.assertEqual(image.header.frame_id, "scope_optical")
            self.assertEqual(image.format, "rgb8; png compressed bgr8")
            self.assertEqual(bytes(image.data), png)
            number("observation/time_s", obs["time_s"])
            point("observation/tip", obs["tip_mm"], "robot")
            water("observation/", obs)
            if version == 4:
                flag("observation/marker_visible", obs["bone_mm"] is not None)
                if obs["bone_mm"] is not None:
                    number("observation/bone_m", obs["bone_mm"] * 0.001)
            if version == 3:
                flag("observation/coated", obs["coated"])
            if "report" in act:
                for key, value in act["report"].items():
                    self.assertEqual(
                        pop("command/report/" + key, "std_msgs/msg/String").data, value
                    )
                continue
            arm = act["arm"]
            water("command/", act["water"])
            flag("command/target_valid", arm["target_mm"] is not None)
            if arm["target_mm"] is not None:
                point("command/target", arm["target_mm"], "robot")
            number("command/speed_m_s", arm["speed_mm_s"] * 0.001)
            number("command/rad_s", arm["rpm"] * math.tau / 60)
            if version == 3:
                flag("command/wax", act["wax"])
            if version == 4:
                flag("command/follow", arm["follow"])
                number("command/bone_m", arm["bone_mm"] * 0.001)
        self.assertFalse(data, "Only the enumerated policy signals may be present")

    def test_two_with_report(self):
        self.check(2, True)

    def test_four_with_marker_dropout(self):
        self.check(4, True)

    def test_three_with_wax_without_report(self):
        self.check(3, False)

    def test_one(self):
        self.check(1, False)

    def test_bad_time_does_not_publish_a_truncated_bag(self):
        def change(i, obs, act):
            if i == 1:
                obs["time_s"] = 0

        name = fixture(self.folder, 2, change=change)
        with self.assertRaises(ValueError):
            export(self.folder, name, self.path)
        self.assertFalse(self.path.exists())

    def test_membership_overwrite_and_checksum(self):
        name = fixture(self.folder, 2)
        with self.assertRaises(ValueError):
            export(self.folder, "../d01.2", self.path)
        self.path.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            export(self.folder, name, self.path)
        self.assertEqual(self.path.read_bytes(), b"keep")
        with records.episode(self.folder, name).open("ab") as raw:
            raw.write(b"bad")
        new = self.path.with_name("changed.mcap")
        with self.assertRaises(ValueError):
            export(self.folder, name, new)
        self.assertFalse(new.exists())
