"""The decision gate and force observation assembly work without ROS or CUDA."""

import unittest
from copy import deepcopy
from examples.ros2 import messages
from examples.ros2.protocol import Pending, local_only, parameters
from tests.test_research_ros import frame


class Protocol(unittest.TestCase):
    def test_localhost_and_non_default_domain_before_creating_any_node(self):
        env = dict(ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", ROS_DOMAIN_ID="89")
        local_only(env)
        for key, value in (
            ("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET"),
            ("ROS_DOMAIN_ID", "0"),
            ("ROS_DOMAIN_ID", ""),
            ("ROS_DOMAIN_ID", "-1"),
            ("ROS_DOMAIN_ID", "00"),
            ("ROS_STATIC_PEERS", "other"),
            ("ROS_DISCOVERY_SERVER", "other"),
            ("RMW_IMPLEMENTATION", "rmw_zenoh_cpp"),
            ("FASTRTPS_DEFAULT_PROFILES_FILE", "overrides.xml"),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                local_only({**env, key: value})

    def test_complete_named_request_or_report_round_trip(self):
        for v in range(1, 5):
            for i in (0, 1):
                _, command, _ = frame(v, i)
                for reply in [
                    command,
                    dict(
                        report=dict(outcome="opened", tissue="ligament", bleeding="dry")
                    ),
                ]:
                    gate = Pending(f"l4-laminotomy/{v}", i)
                    gate.accept(reversed(list(parameters(gate.ticket, reply))))
                    self.assertEqual(gate.answer, reply)
                    with self.assertRaises(ValueError):
                        gate.accept(parameters(gate.ticket, reply))
                    self.assertEqual(gate.answer, reply)

    def test_every_field_required_and_no_reuse_of_old_command_or_ticket(self):
        for v in (2, 3, 4):
            _, action, _ = frame(v, 0)
            old = Pending(f"l4-laminotomy/{v}", 0)
            gate = Pending(f"l4-laminotomy/{v}", 0)
            old.accept(parameters(old.ticket, action))
            with self.assertRaises(ValueError):
                gate.accept(parameters(old.ticket, action))
            valid = list(parameters(gate.ticket, action))
            bad_replies = [valid[:i] + valid[i + 1 :] for i in range(len(valid))]
            bad_replies.extend(
                [
                    valid + [valid[0]],
                    valid + [("note", "secret")],
                    valid + [("arm.target_mm", [0, 0, 0])],
                    valid + [("report.bleeding", "dry")],
                ]
            )
            for fields in bad_replies:
                with self.assertRaises(ValueError):
                    gate.accept(fields)
                self.assertIsNone(gate.answer)
            gate.accept(valid)
            self.assertEqual(gate.answer, action)

    def test_refused_values_do_not_advance(self):
        _, act, _ = frame(4, 0)
        gate = Pending(messages.MOVING, 3)
        for field, v in (
            ("arm.target_mm", [0, 1]),
            ("arm.rpm", 80001.0),
            ("arm.speed_mm_s", -1.0),
            ("water.valve", 1),
            ("water.mouth_mm", None),
            ("water.mouth_mm", [2.801, 0.0, 0.9]),
            ("water.mouth_mm", [0.0, -3.801, 0.8]),
            ("water.height_cm", float("nan")),
            ("water.vacuum_mmhg", 1),
            ("arm.bone_mm", 0.2),
        ):
            obj = deepcopy(act)
            a, b = field.split(".")
            obj[a][b] = v
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate.accept(parameters(gate.ticket, obj))
            self.assertIsNone(gate.answer)
        gate.accept(parameters(gate.ticket, act))
        self.assertEqual(gate.answer, act)
