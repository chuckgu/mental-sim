"""Reversible policy features for l4-laminotomy/2. All positions are in mm.

The same two vectors are used for offline learning and on the live stream.
A missing motion target is distinct from a move to the origin. A report takes
an entire decision and is not a fake movement after the episode ended.
"""

import numpy as np

TASK = "l4-laminotomy/2"
CAMERA = "observation.images.scope"
STATE = "observation.state"
ACTION = "action"
CHANNELS = ("x_mm", "y_mm", "z_mm", "fx_n", "fy_n", "fz_n", "rpm", "power_w")
OBS_KEYS = {
    "time_s",
    "tip_mm",
    "mouth_mm",
    "height_cm",
    "valve",
    "irrigation",
    "vacuum_mmhg",
    "arm",
}
WATER_KEYS = {"mouth_mm", "height_cm", "valve", "irrigation", "vacuum_mmhg"}
STATE_NAMES = (
    "time_s",
    "tip_x",
    "tip_y",
    "tip_z",
    "mouth_x",
    "mouth_y",
    "mouth_z",
    "height_cm",
    "irrigation",
    "valve",
    "vacuum_mmhg",
    *(f"arm_{t:02d}_{name}" for t in range(50) for name in CHANNELS),
)
OUTCOME = ("opened", "handoff")
TISSUE = ("ligament", "dura", "unknown")
BLEEDING = ("dry", "bleeding", "unchecked")
ACTION_NAMES = (
    "has_target",
    "x_mm",
    "y_mm",
    "z_mm",
    "speed_mm_s",
    "rpm",
    "mouth_x",
    "mouth_y",
    "mouth_z",
    "height_cm",
    "irrigation",
    "valve",
    "vacuum_mmhg",
    *OUTCOME,
    *TISSUE,
    *BLEEDING,
)


def vector(values, n):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite numbers")
    return a


def water(a):
    return dict(
        mouth_mm=a[:3].tolist(),
        height_cm=float(a[3]),
        irrigation=bool(a[4] >= 0.5),
        valve=bool(a[5] >= 0.5),
        vacuum_mmhg=float(a[6]),
    )


def resources(o):
    if type(o["irrigation"]) is not bool or type(o["valve"]) is not bool:
        raise ValueError("Expected Boolean valves")
    return (
        *o["mouth_mm"],
        o["height_cm"],
        o["irrigation"],
        o["valve"],
        o["vacuum_mmhg"],
    )


def state(obs):
    if set(obs) != OBS_KEYS or len(obs["tip_mm"]) != 3 or len(obs["mouth_mm"]) != 3:
        raise ValueError("Expected only the published observation fields")
    arm = np.asarray(obs["arm"])
    if arm.shape != (50, 8):
        raise ValueError("Expected 50 wrist samples with 8 channels")
    return vector(
        [obs["time_s"], *obs["tip_mm"], *resources(obs), *arm.ravel()], len(STATE_NAMES)
    )


def observation(values):
    x = vector(values, len(STATE_NAMES))
    return dict(
        time_s=float(x[0]),
        tip_mm=x[1:4].tolist(),
        **water(x[4:11]),
        arm=x[11:].reshape(50, 8).tolist(),
    )


def one_hot(value, options):
    if value not in options:
        raise ValueError(f"Unknown report field {value}")
    return [value == x for x in options]


def action(command):
    if set(command) == {"report"}:
        r = command["report"]
        if set(r) != {"outcome", "tissue", "bleeding"}:
            raise ValueError("Unexpected report fields")
        tail = (
            one_hot(r["outcome"], OUTCOME)
            + one_hot(r["tissue"], TISSUE)
            + one_hot(r["bleeding"], BLEEDING)
        )
        return vector([0.0] * 13 + tail, len(ACTION_NAMES))
    if (
        set(command) != {"arm", "water"}
        or set(command["water"]) != WATER_KEYS
        or set(command["arm"]) != {"target_mm", "speed_mm_s", "rpm"}
    ):
        raise ValueError("Expected a public motion and water command")
    a = command["arm"]
    target = a["target_mm"]
    xyz = (0.0, 0.0, 0.0) if target is None else target
    if len(xyz) != 3 or len(command["water"]["mouth_mm"]) != 3:
        raise ValueError("Positions must have three coordinates")
    return vector(
        [
            target is not None,
            *xyz,
            a["speed_mm_s"],
            a["rpm"],
            *resources(command["water"]),
            *([0.0] * 8),
        ],
        len(ACTION_NAMES),
    )


def reply(values):
    """Read exact commands or one-hot predictions with a 0.5 report threshold."""
    x = vector(values, len(ACTION_NAMES))
    if max(x[13:15]) >= 0.5:
        return dict(
            report=dict(
                outcome=OUTCOME[np.argmax(x[13:15])],
                tissue=TISSUE[np.argmax(x[15:18])],
                bleeding=BLEEDING[np.argmax(x[18:21])],
            )
        )
    arm = dict(
        target_mm=x[1:4].tolist() if x[0] >= 0.5 else None,
        speed_mm_s=float(x[4]),
        rpm=float(x[5]),
    )
    return dict(arm=arm, water=water(x[6:13]))


def schema():
    def numeric(names):
        return dict(dtype="float64", shape=(len(names),), names=list(names))

    return {
        CAMERA: dict(
            dtype="image", shape=(360, 360, 3), names=["height", "width", "channels"]
        ),
        STATE: numeric(STATE_NAMES),
        ACTION: numeric(ACTION_NAMES),
    }
