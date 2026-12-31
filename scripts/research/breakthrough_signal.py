"""Causal detectors for a first opening, on 2 ms arm packets only.

The signal at index i can first affect the command at the end of the 100 ms
packet that contains i. These algorithms have no access to an episode clock,
case identity, reference surface, CT, material label, or the depth of a hole.
"""

import numpy as np

HZ = 500
PACKET = 50
WINDOWS_MS = (4, 10, 20, 30)

# Time suffixes are milliseconds. Compare against one criterion per family.
STRATEGIES = {
    "map": ("loss", "fraction"),
    "direction": ("angle10", "angle40"),
    "power": ("fall2", "rise4", "fall20", "kink4")
    + tuple(f"output{ms}" for ms in WINDOWS_MS),
    "axial": tuple(f"axial{ms}" for ms in WINDOWS_MS),
    "descent": ("speed20", "faster4", "faster20"),
    "joint": ("exchange4", "exchange10") + tuple(f"pair{ms}" for ms in WINDOWS_MS),
}


def lag(x, n):
    t = np.arange(len(x))
    return x[np.maximum(t - n, 0)]


def rolling(x, n):
    """Mean of the last n measurements including now, shorter during startup."""
    a = np.cumsum(x)
    a[n:] -= a[:-n].copy()
    return a / np.minimum(np.arange(1, len(x) + 1), n)


def previous(x, load):
    """Mean at the same place in the preceding pass along a 3 mm groove.

    The next pass starts on reaching the final 0.15 mm. The reduction can
    use a completed pass only. Short jitter around an end cannot flip the
    direction before traversing to the opposite end.
    """
    edge = np.flatnonzero(np.abs(x) >= 1.35)
    sign = x[edge] > 0
    flip = edge[sign != np.r_[False, sign[:-1]]] if len(edge) else edge
    pass_id = np.searchsorted(flip, np.arange(len(x)), side="right")
    cell = np.clip(np.floor(4 * (x + 1.5)).astype(int), 0, 11)
    loc = (pass_id + 1) * 12 + cell
    n = np.bincount(loc)
    values = np.bincount(loc, weights=load) / np.maximum(n, 1)
    return values[loc - 12], pass_id > 0


def channels(arm, along):
    """One scalar trace per candidate. Use the common first-turn arming gate."""
    if arm.ndim != 2 or arm.shape[1] != 7 or not len(arm) or not np.isfinite(arm).all():
        raise ValueError("Expected finite xyz, wrist force and spindle power")
    x = arm[:, 0] * along[0] + arm[:, 1] * along[1]
    z, fx, fy, fz, p = arm[:, 2:].T
    force = rolling(np.sqrt(fx**2 + fy**2 + fz**2), 10)
    ref, enabled = previous(x, force)
    loss = ref - force
    p10 = rolling(p, 10)
    rise4 = p - lag(p, 2)
    v = (lag(z, 10) - z) * 50.0
    fast = (lag(z, 2) - z) * 250.0
    result = dict(
        loss=loss,
        fraction=loss / np.maximum(0.15, ref),
        fall2=lag(p, 1) - p,
        rise4=rise4,
        fall20=lag(p10, 10) - p10,
        kink4=np.abs(rise4 - lag(rise4, 2)),
        speed20=v,
        faster4=fast - lag(fast, 2),
        faster20=v - lag(v, 10),
    )
    for n in (5, 20):
        lateral = np.hypot(rolling(fx, n), rolling(fy, n))
        angle = np.arctan2(np.maximum(0.0, rolling(fz, n)), np.maximum(0.05, lateral))
        result[f"angle{n * 2}"] = lag(angle, n) - angle
    for n in (2, 5):
        # A simultaneous axial release and spindle transient. This is
        # a feature scaling (10 W/N), not a material parameter.
        f = rolling(fz, n)
        result[f"exchange{n * 2}"] = p - lag(p, n) + 10.0 * (lag(f, n) - f)
    for ms in WINDOWS_MS:
        # Both power and axial load use two adjacent windows of the same length.
        n = ms // 2
        q, f = rolling(p, n), rolling(fz, n)
        up = q - lag(q, n)
        unload = lag(f, n) - f
        result[f"output{ms}"] = up
        result[f"axial{ms}"] = unload
        result[f"pair{ms}"] = up + 10.0 * unload
    for s in result.values():
        s[~enabled] = 0.0
    return result


def corrected(score, speed):
    """Suppress apparent releases during retreat of the observed bone.

    speed is measured positive toward the burr (mm/s), using only received
    frames. Halving at -1 mm/s is a hypothesis tested against no correction.
    """
    if speed is None:
        return score
    return score / (1.0 + np.maximum(-speed, 0.0))


def events(score, threshold):
    """Index of each new alarm after >= 100 ms of silence, including the first."""
    if not 0 < threshold < np.inf:
        raise ValueError("Expected a finite positive threshold")
    active = np.flatnonzero(score >= threshold)
    return active[np.diff(active, prepend=-PACKET - 1) > PACKET]


def available(index):
    """Time in seconds of the first opportunity to give a different command."""
    return (index // PACKET + 1) * PACKET / HZ
