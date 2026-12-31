"""A fresh decision ID and one atomic, typed request per simulation step."""

from uuid import uuid4

from .messages import MOVING, WAX, command


def local_only(env):
    """Check before rclpy.init, so a bad invocation never joins a default domain."""
    if env.get("ROS_AUTOMATIC_DISCOVERY_RANGE") != "LOCALHOST" or env.get(
        "ROS_DOMAIN_ID"
    ) not in {str(i) for i in range(1, 102)}:
        raise ValueError(
            "Set ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST and a dedicated ROS_DOMAIN_ID (1–101)"
        )
    if env.get("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp") != "rmw_fastrtps_cpp":
        raise ValueError("Use the Jazzy example with rmw_fastrtps_cpp")
    for key in (
        "ROS_STATIC_PEERS",
        "ROS_DISCOVERY_SERVER",
        "FASTDDS_DEFAULT_PROFILES_FILE",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
    ):
        if env.get(key):
            raise ValueError(f"Remove {key} from the simulation environment")


def parameters(ticket, action):
    """The request uses Studio's unit-bearing field names. ROS topics use SI."""
    yield "ticket", ticket
    for group, fields in action.items():
        if group == "wax":
            yield group, fields
        else:
            for name, value in fields.items():
                yield f"{group}.{name}", value


def _controls(task, fields):
    reply = {}
    for name, value in fields.items():
        if name == "wax":
            reply["wax"] = value
            continue
        group, dot, field = name.partition(".")
        if not dot or group not in ("arm", "water", "report"):
            raise ValueError("Expected arm.*, water.*, wax or report.*")
        reply.setdefault(group, {})[field] = value
    # No inherited switches. Even controls that have defaults in the Studio
    # stream must be present on each motion request from a live ROS client.
    if "report" not in reply:
        if task == WAX and "wax" not in reply:
            raise ValueError("Missing wax command")
        if task == MOVING and not {"follow", "bone_mm"} <= reply.get("arm", {}).keys():
            raise ValueError("Missing tracking commands")
    return reply


def _limits(task, arm, water):
    if not 0 <= arm["speed_mm_s"] <= 7 or not 0 <= arm["rpm"] <= 80_000:
        raise ValueError("Invalid speed or rpm")
    if task == MOVING and (
        abs(arm["bone_mm"]) > 5 or (arm["follow"] and arm["bone_mm"])
    ):
        raise ValueError("Specify either tracking or a bone offset")
    if (
        not 0 <= water["height_cm"] <= 100
        or not -120 <= water["vacuum_mmhg"] <= 0
        or any(abs(x) > 7 for x in water["mouth_mm"])
    ):
        raise ValueError("Invalid water control")
    x, y, z = water["mouth_mm"]
    if z < 1 and (abs(x) > 2.8 or abs(y) > 3.8):
        raise ValueError("Suction mouth outside portal")


class Pending:
    """Exactly one complete submission, including across restarts or new cases."""

    def __init__(self, task, index):
        self.task, self.index = task, index
        self.ticket = f"{index}:{uuid4().hex}"
        self.answer = None

    def accept(self, pairs):
        if self.answer is not None:
            raise ValueError("This decision was already submitted")
        fields = {}
        for name, value in pairs:
            if name in fields:
                raise ValueError("Duplicate field")
            fields[name] = value
        if fields.pop("ticket", None) != self.ticket:
            raise ValueError("Missing or stale decision ticket")
        reply = _controls(self.task, fields)
        try:
            # Same public field and type checks as the exported command topics.
            list(command(self.task, self.index, reply))
            if "report" not in reply:
                _limits(self.task, reply["arm"], reply["water"])
        except (TypeError, OverflowError) as error:
            raise ValueError("Invalid command value") from error
        self.answer = reply
