"""Exercise the policy boundary without importing ROS, MCAP or a simulator."""

import math
from pathlib import Path
import struct
import unittest
import zlib

from examples.ros2 import messages


def png(i):
    def chunk(name, body):
        return (
            struct.pack(">I", len(body))
            + name
            + body
            + struct.pack(">I", zlib.crc32(name + body))
        )

    head = struct.pack(">IIBBBBB", 360, 360, 8, 2, 0, 0, 0)
    rgb = (b"\0" + bytes((1, 200, i % 256)) * 360) * 360
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(rgb))
        + chunk(b"IEND", b"")
    )


def manifest(version):
    channels = "x_mm y_mm z_mm fx_n fy_n fz_n rpm power_w".split()
    if version == 4:
        channels.append("bone_mm")
    return dict(
        format="drillbench.demos/1",
        task=f"l4-laminotomy/{version}",
        episodes=[f"d01.{version}"],
        fps=10,
        arm=dict(rows=50, step_s=0.002, channels=channels),
        image_shape=[360, 360, 3],
        profile={"internal": "never_export_this"},
    )


def frame(version, i):
    arm = []
    for n in range(i * 50, (i + 1) * 50):
        row = [1.0, n / 100, -3.4, -0.13, n / 73, 1.234, 60000 + n, n * 0.25]
        if version == 4:
            row.append(0.023 * n)
        arm.append(row)
    obs = dict(
        time_s=i / 10,
        arm=arm,
        tip_mm=arm[-1][:3],
        mouth_mm=[1.25, -1.63, 0.91],
        height_cm=52.3,
        irrigation=i % 2 == 0,
        valve=False,
        vacuum_mmhg=-70.0,
    )
    act = dict(
        arm=dict(
            target_mm=None if i % 2 else [-1.2, 0.9, 2.35], speed_mm_s=1.55, rpm=63000
        ),
        water=dict(
            mouth_mm=[-2.43, 1.75, 0.8],
            height_cm=51.9,
            irrigation=False,
            valve=True,
            vacuum_mmhg=-80.0,
        ),
    )
    if version == 4:
        obs["bone_mm"] = None if i == 1 else -0.3 * i
        act["arm"].update(follow=i == 0, bone_mm=0.0 if i == 0 else 0.45)
    if version == 3:
        obs["coated"] = bool(i)
        act["wax"] = i == 1
    return obs, act, png(i)


class Stream(unittest.TestCase):
    def test_clock_and_namespace(self):
        for version in (1, 2, 3, 4):
            spec = manifest(version)
            task = spec["task"]
            messages.check_layout(task, spec["arm"], 10)
            for i in (0, 1, 10):
                obs, act, image = frame(version, i)
                rows = list(messages.observation(task, i, obs, image))
                rows.extend(messages.command(task, i, act))
                self.assertTrue(all(m.topic.startswith("/drillbench/") for m in rows))
                stamps = [m.ns for m in rows]
                self.assertEqual(sorted(stamps), stamps)
                samples = [m.ns for m in rows if m.topic == "/drillbench/arm/wrench"]
                self.assertEqual(
                    samples, [i * 100_000_000 + k * 2_000_000 for k in range(1, 51)]
                )
                last = {m.topic: m.body for m in rows}
                self.assertEqual(
                    last["/drillbench/clock"]["clock"],
                    last["/drillbench/arm/tip"]["header"]["stamp"],
                )
                self.assertAlmostEqual(
                    last["/drillbench/arm/tip"]["pose"]["position"]["z"], -0.0034
                )
                self.assertAlmostEqual(
                    last["/drillbench/command/speed_m_s"]["data"], 0.00155
                )
                self.assertEqual(
                    last["/drillbench/observation/image/compressed"]["data"], image
                )

    def test_invalid_records_are_not_relabelled(self):
        task = "l4-laminotomy/2"
        arm = manifest(2)["arm"]
        with self.assertRaises(ValueError):
            messages.check_layout(task, {**arm, "channels": arm["channels"][::-1]}, 10)
        obs, act, image = frame(2, 1)
        for patch in (
            {"time_s": 0.0},
            {"arm": obs["arm"][:-1]},
            {"height_cm": math.nan},
            {"arm": [obs["arm"][0][:-1]] * 50},
            {"truth": "never_export_this"},
        ):
            with self.assertRaises(ValueError):
                list(messages.observation(task, 1, {**obs, **patch}, image))
        with self.assertRaises(ValueError):
            list(messages.observation(task, 1, obs, b"broken image"))
        for bad in (
            {**act, "note": "hidden"},
            {**act, "water": {}},
            {
                "report": {
                    "tissue": "never_export_this",
                    "bleeding": "dry",
                    "outcome": "opened",
                }
            },
        ):
            with self.assertRaises(ValueError):
                list(messages.command(task, 1, bad))

    def test_marker_darkness_is_not_zero(self):
        for i in (0, 1, 2):
            obs, _, image = frame(4, i)
            data = {
                m.topic: m.body
                for m in messages.observation("l4-laminotomy/4", i, obs, image)
            }
            self.assertEqual(
                data["/drillbench/observation/marker_visible"]["data"], i != 1
            )
            self.assertEqual("/drillbench/observation/bone_m" in data, i != 1)
            self.assertAlmostEqual(
                data["/drillbench/arm/bone_m"]["data"], obs["arm"][-1][-1] / 1000
            )


class Guides(unittest.TestCase):
    def test_replay_stays_local_in_both_languages(self):
        root = Path(__file__).resolve().parents[1]
        docs = root / "docs/product/research"
        for folder in (docs, docs / "en"):
            self.assertIn("(ROS2.md)", (folder / "LEARN.md").read_text())
            text = (folder / "ROS2.md").read_text()
            self.assertIn("examples/ros2/requirements.txt", text)
            self.assertIn(
                "examples.ros2.export .build/demos d01.2 .build/d01.mcap", text
            )
            play = [line for line in text.splitlines() if "ros2 bag play" in line]
            self.assertEqual(
                play,
                [
                    "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=89 ros2 bag play .build/d01.mcap --delay 3"
                ],
            )
            self.assertIn("/drillbench/", text)
        for path in ("requirements-studio.txt", "examples/learning/requirements.txt"):
            self.assertNotIn("mcap", (root / path).read_text().lower())

    def test_topic_tables_and_submission_fields_cover_all_versions(self):
        from examples.ros2.protocol import parameters

        topics = {}
        fields = set()
        for v in (1, 2, 3, 4):
            task = manifest(v)["task"]
            obs, motion, png = frame(v, 0)
            report = dict(
                report=dict(outcome="handoff", tissue="dura", bleeding="unchecked")
            )
            for item in messages.observation(task, 0, obs, png):
                topics[item.topic] = item.kind
            for action in (motion, report):
                for item in messages.command(task, 0, action):
                    topics[item.topic] = item.kind
                fields.update(dict(parameters("ticket", action)))
        docs = Path(__file__).resolve().parents[1] / "docs/product/research"
        for folder in (docs, docs / "en"):
            source = (folder / "ROS2.md").read_text()
            rows = [s for s in source.splitlines() if s.startswith("|")]
            for topic, kind in topics.items():
                path = "`" + topic.removeprefix("/drillbench/") + "`"
                self.assertTrue(
                    any(path in r and kind.split("/")[-1] in r for r in rows), path
                )
            for name in fields:
                self.assertTrue(any("`" + name + "`" in r for r in rows), name)
            self.assertIn("command/target.point.x = 0.0012", source)
            self.assertIn("arm.target_mm[0] = 1.2", source)
            self.assertIn("Missing or stale decision ticket", source)
            self.assertIn("/clock:=/drillbench/clock", source)
