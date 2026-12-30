"""Independent 10 Hz checks. The frozen solvers retain their own substep checks."""

from itertools import pairwise
import math

from drillbench.studio.cannula import SPEED
from drillbench.studio.perfusion import HEIGHT_RATE


def relative(a, b):
    e = abs(a - b) / max(abs(a), abs(b), 1.0e-15)
    if not e <= 1.0e-6:
        raise ValueError("Stored volume does not balance")
    return e


def visibility(row):
    if "field" in row:
        # Blood-only transmission must not depend on particle extinction.
        for view in ("floor", "field"):
            full, alt = row[view], row[view + "_q1"]
            if full is None and alt is None:
                continue
            if full is None or alt is None or full["blood"] != alt["blood"]:
                raise ValueError("Inconsistent channel measurement")
            for key in ("dust", "combined", "blood"):
                yield from zip(full[key], alt[key], strict=True)
    else:
        for key in (
            "transmission",
            "floor_visible",
            "half_transmission",
            "half_floor_visible",
        ):
            yield row[key], row[key + "_q1"]


def verify_fluid(trace, compliance=None):
    if not trace:
        raise ValueError("Missing liquid history")
    peak_speed = water = particles = blood = storage = 0.0
    for r in trace:
        for key in ("mineral", "marrow"):
            x = r[key + "_mm3"]
            parts = [x[k] for k in ("suspended", "deposited", "aspirated", "exited")]
            if not all(v >= 0 for v in parts):
                raise ValueError("Negative particle inventory")
            total = math.fsum(parts)
            particles = max(particles, relative(x["released"], total))
            if not 0.0 <= r["roof_" + key + "_mm3"] <= x["suspended"] + 1.0e-10:
                raise ValueError("Lid filter exceeds suspension")
        relative(r["roof_mm3"], r["roof_mineral_mm3"] + r["roof_marrow_mm3"])
        for a, b in visibility(r):
            if a is None and b is None:
                continue
            if (
                a is None
                or b is None
                or not (0 <= a <= b + 1.0e-7 and 0 <= b <= 1.0000001)
            ):
                raise ValueError("Visibility is inconsistent with extinction")
        if compliance is None:
            inlet, portal, suction = r["water_ml"]
            water = max(water, relative(inlet, portal + suction))
        else:
            inlet, portal, suction, stored, wall, vein = r["water_ml"]
            # Inlet and storage are signed. Blood is included in total liquid.
            flux = (inlet, -portal, -suction, -stored, wall, vein)
            if not all(map(math.isfinite, flux)):
                raise ValueError("Non-finite liquid flux")
            water = max(
                water,
                relative(
                    math.fsum(max(0.0, x) for x in flux),
                    math.fsum(max(0.0, -x) for x in flux),
                ),
            )
            total = math.fsum(
                r["blood_" + k + "_ml"]
                for k in ("liquid", "storage", "portal", "suction", "reverse")
            )
            blood = max(
                blood,
                relative(r["blood_ml"], wall + vein),
                relative(r["blood_ml"], total),
            )
            residual = abs(
                stored - compliance * (r["pressure_mmhg"] - trace[0]["pressure_mmhg"])
            )
            if not residual <= 1.0e-6:
                raise ValueError("Compliance does not match reservoir balance")
            storage = max(storage, residual)
    for prev, r in pairwise(trace):
        dt = r["time_s"] - prev["time_s"]
        if dt < 0.0 or (
            compliance is not None
            and abs(r["height_cm"] - prev["height_cm"]) > dt * HEIGHT_RATE + 1.0e-8
        ):
            raise ValueError("Unexpected reservoir motion or clock")
        if prev["mouth_mm"] is None and prev["time_s"] == 0.0 and compliance is None:
            continue  # The lavage fixture introduces the tube on the first command.
        if prev["mouth_mm"] is None and r["mouth_mm"] is None and compliance is None:
            continue
        if prev["mouth_mm"] is None or r["mouth_mm"] is None:
            raise ValueError("Missing tube position")
        distance = math.dist(prev["mouth_mm"], r["mouth_mm"])
        if not distance <= dt * SPEED + 1.0e-8:
            raise ValueError("Unexpected tube displacement")
        if dt > 0:
            peak_speed = max(peak_speed, distance / dt)
    result = dict(
        samples=len(trace),
        max_water_relative=water,
        max_material_relative=particles,
        max_speed_mm_s=peak_speed,
    )
    if compliance is not None:
        result.update(max_blood_relative=blood, max_compliance_error_ml=storage)
    return result


def verify_ports(trace, circuit):
    """Check each gauge reading against its signed ports, including a shut feed.

    The input is the instantaneous flow at a retained tick. No inverse inference
    about the samples between ticks or the local pressure in the MAC grid.
    """
    from drillbench.studio.hydraulics import head_mmhg

    if not trace:
        raise ValueError("Missing port readings")
    peak = dict(rate_ml_min=0.0, tube_mmhg=0.0, load_mn=0.0)

    def residual(key, value):
        error = abs(value)
        if not error <= 1.0e-6:
            raise ValueError("Inconsistent hydraulic reading " + key)
        peak[key] = max(peak[key], error)

    for row in trace:
        p = row["pressure_mmhg"]
        f = row["open_fraction"]
        a = row["action"]
        if not 0.0 <= f <= 1.0 or not p >= 0:
            raise ValueError("Invalid opening or pressure")
        feed = a.get("irrigation", True)
        q = row["suction_ml_min"]
        dp = p - a["vacuum_mmhg"]
        if a["valve"] and f > 0:
            residual("tube_mmhg", circuit.tube.drop(q, f) - dp)
        else:
            residual("rate_ml_min", q)
        load = circuit.tube.load_mn(dp, q, f) if a["valve"] else 0.0
        residual("load_mn", load - row["seal_mn"])
        inlet = (head_mmhg(row["height_cm"]) - p) / circuit.r_in if feed else 0.0
        residual("rate_ml_min", inlet - row["inlet_ml_min"])
        residual("rate_ml_min", p / circuit.r_out - row["portal_ml_min"])
        residual(
            "rate_ml_min",
            row["inlet_ml_min"]
            + row["blood_ml_min"]
            - row["portal_ml_min"]
            - q
            - row["storage_ml_min"],
        )
    return peak
