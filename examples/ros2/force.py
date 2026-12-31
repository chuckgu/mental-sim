"""Run the public force example as a local ROS 2 client of the Studio bridge."""

import json
import sys

import rclpy
from geometry_msgs.msg import PointStamped, WrenchStamped
from rcl_interfaces.srv import SetParametersAtomically
from rclpy.parameter import Parameter
from std_msgs.msg import Bool, String

from examples.research.laminotomy import ByForce
from .bridge import history, local_node
from .messages import MOVING, SAMPLE_NS, STEP_NS, WAX
from .protocol import parameters


def stamp(msg):
    t = msg.header.stamp
    return t.sec * 1_000_000_000 + t.nanosec


def submission(ticket, action):
    fields = [
        Parameter(k, value=v).to_parameter_msg() for k, v in parameters(ticket, action)
    ]
    return SetParametersAtomically.Request(parameters=fields)


class Force:
    def __init__(self, node):
        self.node = node
        self.finished = False
        self.hello = None
        self.ticket = None
        self.tip = None
        self.rows = {}
        self.client = node.create_client(SetParametersAtomically, "submit")
        node.create_subscription(String, "hello", self.configure, history())
        node.create_subscription(String, "decision", self.decide, history())
        node.create_subscription(WrenchStamped, "arm/wrench", self.wrist, history(50))
        node.create_subscription(
            PointStamped, "observation/tip", self.centre, history()
        )
        node.create_subscription(Bool, "finished", self.finish, history())

    def configure(self, message):
        self.hello = json.loads(message.data)

    def decide(self, message):
        self.ticket = message.data

    def centre(self, message):
        self.tip = message

    def wrist(self, message):
        f = message.wrench.force
        self.rows[stamp(message)] = [None, None, None, f.x, f.y, f.z]

    def finish(self, message):
        self.finished = message.data

    def ready(self):
        if not self.ticket or self.hello is None or self.tip is None:
            return False
        # DDS can deliver the ticket before the samples on other topics.
        i = int(self.ticket.split(":")[0])
        end = (i + 1) * STEP_NS
        return stamp(self.tip) == end and self.rows.keys() == set(
            range(end - STEP_NS + SAMPLE_NS, end + 1, SAMPLE_NS)
        )

    def receive(self):
        """Wait for the 50 wrist samples and tip that belong to this ticket."""
        while rclpy.ok() and not self.finished:
            if self.ready() and self.client.service_is_ready():
                return True
            rclpy.spin_once(self.node, timeout_sec=0.1)
        return False

    def submit(self, action):
        """On rejection, keep this window so the caller can correct its request."""
        if not self.ready():
            raise RuntimeError("Wait for the matching ticket, tip and wrist samples")
        current = self.ticket, self.tip, self.rows
        request = submission(self.ticket, action)
        # Samples for the next step can arrive before the service acknowledgement.
        self.ticket, self.tip, self.rows = None, None, {}
        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future)
        result = future.result().result
        if not result.successful and self.ticket is None:
            self.ticket, self.tip, self.rows = current
        return result

    def step(self):
        if self.ticket.startswith("0:"):
            self.policy = ByForce(self.hello)
        p = self.tip.point
        # Studio encodes robot positions to one micrometre.
        obs = dict(
            tip_mm=[round(v * 1000, 3) for v in (p.x, p.y, p.z)],
            arm=[self.rows[t] for t in sorted(self.rows)],
        )
        action = self.policy(obs)
        if "report" not in action:
            if self.hello["task"] == WAX:
                action["wax"] = False
            if self.hello["task"] == MOVING:
                action["arm"].update(follow=False, bone_mm=0.0)
        result = self.submit(action)
        if not result.successful:
            raise RuntimeError(result.reason)

    def run(self):
        count = 0
        while self.receive():
            self.step()
            count += 1
        return count


def main():
    with local_node("by_force") as node:
        client = Force(node)
        print("Waiting for /drillbench/decision", file=sys.stderr, flush=True)
        count = client.run()
        print(f"Submitted {count} decisions", file=sys.stderr)


if __name__ == "__main__":
    main()
