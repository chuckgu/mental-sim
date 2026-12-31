"""Run a Studio command after -- and offer each observation to a local ROS 2 policy."""

from argparse import ArgumentParser, REMAINDER
from array import array
from base64 import b64decode
from contextlib import contextmanager
import json
import os
from time import monotonic

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rcl_interfaces.srv import SetParametersAtomically
from rosidl_runtime_py.set_message import set_message_fields
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import Bool, String

from examples.research.laminotomy import connect
from .messages import PREFIX, check_layout, command, history_depth, observation
from .protocol import Pending, local_only


@contextmanager
def local_node(name):
    local_only(os.environ)
    os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    os.environ["SKIP_DEFAULT_XML"] = "1"
    rclpy.init(args=[])
    try:
        node = Node(
            name,
            namespace=PREFIX,
            start_parameter_services=False,
            enable_rosout=False,
            cli_args=[
                "--ros-args",
                "-r",
                f"/parameter_events:={PREFIX}/parameter_events",
            ],
        )
        try:
            yield node
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


def history(depth=1):
    # Late subscribers can still retrieve every sample of a paused decision.
    return QoSProfile(depth=depth, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def _values(request):
    for field in request.parameters:
        item = Parameter.from_parameter_msg(field)
        value = item.value
        yield item.name, value.tolist() if isinstance(value, array) else value


class Relay:
    """Only submit() accepts actions. No topic from a bag can advance Studio."""

    def __init__(self, node):
        self.node = node
        self.pubs = {}
        self.hello = node.create_publisher(String, "hello", history())
        self.decision = node.create_publisher(String, "decision", history())
        self.finished = node.create_publisher(Bool, "finished", history())
        self.pending = None
        node.create_service(SetParametersAtomically, "submit", self.submit)

    def submit(self, request, response):
        try:
            if self.pending is None:
                raise ValueError("No pending decision")
            self.pending.accept(_values(request))
        except (ValueError, TypeError, IndexError) as error:
            response.result.reason = str(error)
        else:
            response.result.successful = True
        return response

    def publish(self, signals):
        for message in signals:
            topic = message.topic
            if topic not in self.pubs:
                cls = get_message(message.kind)
                depth = history_depth(topic)
                self.pubs[topic] = self.node.create_publisher(
                    cls, topic, history(depth)
                )
            pub = self.pubs[topic]
            value = pub.msg_type()
            set_message_fields(value, message.body)
            pub.publish(value)

    def start(self, hello):
        check_layout(hello["task"], hello["arm"], hello["hz"])
        self.task = hello["task"]
        self.window = hello["timeout_s"]
        self.index = 0
        # Preserve the public plan and camera, never a case ID or outcome.
        keys = ("task", "plan", "camera", "water", "arm", "hz", "marker", "timeout_s")
        self.hello.publish(
            String(data=json.dumps({k: hello[k] for k in keys if k in hello}))
        )
        return self.step

    def step(self, obs):
        # Respect the Studio stream's existing response window. No process
        # deadline, cancellation signal or fallback action is installed here.
        deadline = monotonic() + self.window
        public = dict(obs)
        image = b64decode(public.pop("rgb_png"), validate=True)
        self.publish(observation(self.task, self.index, public, image))
        turn = Pending(self.task, self.index)
        self.pending = turn
        try:
            self.decision.publish(String(data=turn.ticket))
            while turn.answer is None:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise RuntimeError("Studio policy response window expired")
                rclpy.spin_once(self.node, timeout_sec=remaining)
        finally:
            self.pending = None
        self.publish(command(self.task, self.index, turn.answer))
        self.index += 1
        return turn.answer


def run(argv):
    with local_node("bridge") as node:
        relay = Relay(node)
        try:
            return connect(argv, relay.start)
        finally:
            if rclpy.ok():
                relay.finished.publish(Bool(data=True))
                relay.finished.wait_for_all_acked()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("studio", nargs=REMAINDER)
    args = parser.parse_args()
    if len(args.studio) < 2 or args.studio[0] != "--":
        parser.error("Provide the Studio command after --")
    try:
        print(json.dumps(run(args.studio[1:])))
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
