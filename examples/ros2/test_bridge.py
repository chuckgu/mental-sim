"""CPU end-to-end check. Run in a dedicated localhost-only ROS 2 domain."""

import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from examples.research.laminotomy import ByForce, connect, FORMAT
from tests.test_research_ros import frame, manifest


def fake_studio(path):
    """An arm that reaches each goal immediately. No simulator or GPU imports."""

    def emit(kind, **fields):
        print(json.dumps(dict(type=kind, **fields)), flush=True)

    _, start, _ = frame(2, 0)
    plan = dict(
        radius_mm=1.65,
        line_mm=[[-1.14, -0.9], [1.14, 0.9]],
        thickness_mm=6.0,
        rpm=80000.0,
    )
    emit(
        "hello",
        format=FORMAT,
        task="l4-laminotomy/2",
        episodes=2,
        hz=10,
        arm=manifest(2)["arm"],
        water=start["water"],
        plan=plan,
        camera={},
        timeout_s=60,
    )
    decisions = []
    count = 0
    for episode in range(2):
        pos = [0.0, 0.0, 3.15]
        for i in range(60):
            obs, _, png = frame(2, i)
            # Same 1 µm position encoder as the public Studio observations.
            pos = [round(x, 3) for x in pos]
            obs["tip_mm"] = pos
            for n, row in enumerate(obs["arm"]):
                row[:3] = pos
                row[3:6] = [
                    0.0,
                    0.0,
                    0.01 if pos[2] > 1.65 or pos[2] < -4.3 else 0.8 + n / 500,
                ]
            obs["rgb_png"] = base64.b64encode(png).decode("ascii")
            emit("observe", episode=episode, id=count, obs=obs)
            action = json.loads(input())
            assert action["id"] == count
            count += 1
            decisions.append(action)
            if "report" in action:
                break
            pos = action["arm"]["target_mm"]
        else:
            raise RuntimeError("Missing report")
        end = (
            "success"
            if action["report"]
            == dict(outcome="opened", tissue="ligament", bleeding="dry")
            else "other"
        )
        emit("terminal", episode=episode, end=end, obs=obs)
        decisions.append(dict(end=end))
    path.write_text(json.dumps(decisions))
    emit("complete", episodes=2, requests=count)


class Bridge(unittest.TestCase):
    def test_real_service_ignores_replay_topics_and_rejects_stale_or_partial_requests(
        self,
    ):
        import rclpy
        from rcl_interfaces.srv import SetParametersAtomically
        from rosgraph_msgs.msg import Clock
        from std_msgs.msg import String
        from .bridge import Relay, history, local_node
        from .force import submission

        with local_node("test_submit") as node:
            relay = Relay(node)
            ask = node.create_client(SetParametersAtomically, "submit")
            self.assertTrue(ask.wait_for_service(timeout_sec=3.0))
            hello = dict(
                task="l4-laminotomy/4", arm=manifest(4)["arm"], hz=10, timeout_s=10.0
            )
            step = relay.start(hello)
            out = []
            tickets = []
            clocks = []
            accepted = []

            def next_step(msg):
                k = len(tickets)
                tickets.append(msg.data)
                _, action, _ = frame(4, k)
                # A recorded command, a request with a missing field and a
                # complete request for a different step cannot advance the clock.
                from .messages import command

                relay.publish(command(hello["task"], k, action))
                wrong = submission(tickets[0] if k else "old", action)
                partial = submission(msg.data, action)
                partial.parameters.pop()

                def rejected(future):
                    out.append(future.result().result.successful)
                    if len(out) % 2:
                        ask.call_async(partial).add_done_callback(rejected)
                    else:
                        accepted.append(ask.call_async(submission(msg.data, action)))

                ask.call_async(wrong).add_done_callback(rejected)

            node.create_subscription(String, "decision", next_step, history())
            node.create_subscription(
                Clock, "clock", lambda msg: clocks.append(msg.clock.nanosec), history()
            )
            for i in range(2):
                obs, act, png = frame(4, i)
                actual = step(dict(obs, rgb_png=base64.b64encode(png).decode("ascii")))
                self.assertEqual(actual, act)
                self.assertEqual(out, [False] * (2 * i + 2))
                rclpy.spin_until_future_complete(node, accepted[i])
                self.assertTrue(accepted[i].result().result.successful)
            self.assertEqual(clocks, [100_000_000, 200_000_000])
            self.assertTrue(
                all(
                    name.startswith("/drillbench/")
                    for name, _ in node.get_topic_names_and_types()
                )
            )

    def test_jazzy_force_policy_matches_stdio_across_reset(self):
        from .bridge import run

        with tempfile.TemporaryDirectory() as tmp:
            one, two = [Path(tmp) / key for key in ("stdio", "ros")]
            fake = [sys.executable, "-m", "examples.ros2.test_bridge", "--fake"]
            direct = connect([*fake, one], ByForce)
            with subprocess.Popen(
                [sys.executable, "-m", "examples.ros2.force"]
            ) as policy:
                result = run([*fake, two])
            self.assertEqual(policy.returncode, 0)
            self.assertEqual(direct, result)
            self.assertEqual(json.loads(one.read_text()), json.loads(two.read_text()))
            self.assertEqual(one.read_text().count('"end": "success"'), 2)


if __name__ == "__main__" and sys.argv[1:2] == ["--fake"]:
    fake_studio(Path(sys.argv[2]))
