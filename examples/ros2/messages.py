"""One ROS 2 wire mapping for recorded and live laminotomy decisions.

Plain Python throughout. Only public signals and the operator's own commands
have a representation here. The MCAP writer and the ROS node are independent.
"""

from math import isfinite, pi
from struct import pack
from typing import NamedTuple

PREFIX = "/drillbench"
STEP_NS = 100_000_000
SAMPLE_NS = 2_000_000
RGB_HEADER = b"\x89PNG\r\n\x1a\n" + pack(">I4sIIBB", 13, b"IHDR", 360, 360, 8, 2)
MMHG_PA = 133.322387415
RAD_S = pi / 30
ARM = "x_mm y_mm z_mm fx_n fy_n fz_n rpm power_w".split()
WATER = {"mouth_mm", "height_cm", "valve", "vacuum_mmhg", "irrigation"}
MOTION = {"target_mm", "speed_mm_s", "rpm"}
REPORT = {
    "outcome": ("opened", "handoff"),
    "tissue": ("ligament", "dura", "unknown"),
    "bleeding": ("dry", "bleeding", "unchecked"),
}
MOVING = "l4-laminotomy/4"
WAX = "l4-laminotomy/3"
EXTRA = {
    "l4-laminotomy/1": set(),
    "l4-laminotomy/2": set(),
    WAX: {"coated"},
    MOVING: {"bone_mm"},
}


class Message(NamedTuple):
    ns: int
    topic: str
    kind: str
    body: dict


def history_depth(topic):
    """Cache exactly one decision for subscribers joining while time is paused."""
    return 50 if topic.startswith(PREFIX + "/arm/") else 1


def check_layout(task, arm, hz):
    columns = ARM + (["bone_mm"] if task == MOVING else [])
    if (
        task not in EXTRA
        or hz != 10
        or arm != dict(channels=columns, rows=50, step_s=0.002)
    ):
        raise ValueError(
            "Expected 10 Hz decisions with 50 ordered wrist samples at 500 Hz"
        )


def _fields(row, names):
    if not isinstance(row, dict) or row.keys() != set(names):
        raise ValueError(f"Expected exactly {sorted(names)}")


def _number(x):
    if type(x) not in (float, int) or not isfinite(x):
        raise ValueError("Expected a finite signal")
    return float(x)


def _flag(x):
    if type(x) is not bool:
        raise ValueError("Expected a valve or status bit")
    return x


def _xyz(point, scale=1.0):
    if len(point) != 3:
        raise ValueError("Expected three coordinates")
    return {k: _number(x) * scale for k, x in zip("xyz", point)}


def _stamp(ns):
    sec, nanosec = divmod(ns, 1_000_000_000)
    return dict(sec=sec, nanosec=nanosec)


def _geometry(ns, name, kind, frame, **values):
    header = dict(stamp=_stamp(ns), frame_id=frame)
    return Message(
        ns,
        PREFIX + name,
        f"geometry_msgs/msg/{kind}Stamped",
        dict(header=header, **values),
    )


def _point(ns, name, frame, mm):
    return _geometry(ns, name, "Point", frame, point=_xyz(mm, 0.001))


def _scalar(ns, name, value):
    kind = {float: "Float64", bool: "Bool", str: "String"}[type(value)]
    return Message(ns, PREFIX + name, "std_msgs/msg/" + kind, dict(data=value))


def _water(ns, parent, w):
    yield _point(ns, parent + "/mouth", "scope", w["mouth_mm"])
    yield _scalar(ns, parent + "/height_m", _number(w["height_cm"]) / 100)
    yield _scalar(ns, parent + "/vacuum_pa", _number(w["vacuum_mmhg"]) * MMHG_PA)
    for field in ("irrigation", "valve"):
        yield _scalar(ns, parent + "/" + field, _flag(w[field]))


def observation(task, index, obs, png):
    """Date the complete initial 100 ms wrist history before the first picture."""
    _fields(obs, WATER | {"time_s", "tip_mm", "arm"} | EXTRA[task])
    end = (index + 1) * STEP_NS
    t = _number(obs["time_s"])
    if round(t * 1e9) != index * STEP_NS or len(obs["arm"]) != 50:
        raise ValueError("Missing or out-of-order 10 Hz observation")
    if not png.startswith(RGB_HEADER):
        raise ValueError("Expected the original 360 x 360 RGB8 PNG")
    for i, row in enumerate(obs["arm"]):
        if len(row) != (9 if task == MOVING else 8):
            raise ValueError("Wrong wrist channel count")
        ns = end - (49 - i) * SAMPLE_NS
        # The wrist supplies no quaternion or torque. Use the fixed robot axes.
        pose = dict(
            position=_xyz(row[:3], 0.001), orientation=dict(x=0.0, y=0.0, z=0.0, w=1.0)
        )
        wrench = dict(force=_xyz(row[3:6]), torque=_xyz((0, 0, 0)))
        yield _geometry(ns, "/arm/tip", "Pose", "robot", pose=pose)
        yield _geometry(ns, "/arm/wrench", "Wrench", "robot", wrench=wrench)
        yield _scalar(ns, "/arm/rad_s", _number(row[6]) * RAD_S)
        yield _scalar(ns, "/arm/power_w", _number(row[7]))
        if task == MOVING:
            yield _scalar(ns, "/arm/bone_m", _number(row[8]) / 1000)
    base = "/observation"
    yield _scalar(end, base + "/time_s", t)
    yield _point(end, base + "/tip", "robot", obs["tip_mm"])
    yield from _water(end, base, obs)
    if task == WAX:
        yield _scalar(end, base + "/coated", _flag(obs["coated"]))
    if task == MOVING:
        marker = obs["bone_mm"]
        yield _scalar(end, base + "/marker_visible", marker is not None)
        if marker is not None:
            yield _scalar(end, base + "/bone_m", _number(marker) / 1000)
    header = dict(stamp=_stamp(end), frame_id="scope_optical")
    yield Message(
        end,
        PREFIX + base + "/image/compressed",
        "sensor_msgs/msg/CompressedImage",
        dict(header=header, format="rgb8; png compressed bgr8", data=png),
    )
    yield Message(
        end, PREFIX + "/clock", "rosgraph_msgs/msg/Clock", dict(clock=_stamp(end))
    )


def command(task, index, action):
    """Only the policy's own report is public. It can be wrong or absent."""
    end = (index + 1) * STEP_NS
    base = "/command"
    if "report" in action:
        _fields(action, {"report"})
        report = action["report"]
        _fields(report, REPORT)
        for field, choices in REPORT.items():
            if report[field] not in choices:
                raise ValueError("Unknown report value")
            yield _scalar(end, base + "/report/" + field, report[field])
        return
    # Earlier motion commands remain legal on /3 and /4, without extra fields.
    wax = task == WAX and "wax" in action
    _fields(action, {"arm", "water"} | ({"wax"} if wax else set()))
    arm, water = action["arm"], action["water"]
    ride = task == MOVING and ("follow" in arm or "bone_mm" in arm)
    _fields(arm, MOTION | ({"follow", "bone_mm"} if ride else set()))
    _fields(water, WATER)
    yield _scalar(end, base + "/target_valid", arm["target_mm"] is not None)
    if arm["target_mm"] is not None:
        yield _point(end, base + "/target", "robot", arm["target_mm"])
    yield _scalar(end, base + "/speed_m_s", _number(arm["speed_mm_s"]) / 1000)
    yield _scalar(end, base + "/rad_s", _number(arm["rpm"]) * RAD_S)
    yield from _water(end, base, water)
    if wax:
        yield _scalar(end, base + "/wax", _flag(action["wax"]))
    if ride:
        yield _scalar(end, base + "/follow", _flag(arm["follow"]))
        yield _scalar(end, base + "/bone_m", _number(arm["bone_mm"]) / 1000)
