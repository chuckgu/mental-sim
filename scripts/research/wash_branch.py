"""Resume the exact physical history on another compatible mechanical tail.

Only an in-memory diagnostic branch. Allocations, future commands, command
outputs, new-source samples and all CUDA graphs remain local to each arm.
"""

from copy import copy
import numpy as np
from drillbench.engine import wp
from drillbench.studio.lavage import Lavage


def _values(a, b, keys):
    for k in keys.split():
        setattr(b, k, copy(getattr(a, k)))


def _arrays(a, b, keys):
    for k in keys.split():
        wp.copy(getattr(b, k), getattr(a, k))


def check_prefix(a, b):
    tick = a.tick()
    us = a.elapsed_us
    if (
        a.resolution != b.resolution
        or b.elapsed_us
        or not us
        or a.irrigation != b.irrigation
    ):
        raise ValueError("Incompatible branch")
    if (
        a.tape.trial.world.grid.h != b.tape.trial.world.grid.h
        or not np.array_equal(
            a.tape.trial.world.grid.solid, b.tape.trial.world.grid.solid
        )
        or a.tape.trial.world.case != b.tape.trial.world.case
        or not np.array_equal(a.times[: tick + 1], b.times[: tick + 1])
        or a.tape.trial.samples[:tick].tobytes()
        != b.tape.trial.samples[:tick].tobytes()
        or not np.array_equal(a.tape.ends[:tick], b.tape.ends[:tick])
        or not np.array_equal(
            a.tape.cells[: a.tape.ends[tick - 1]], b.tape.cells[: b.tape.ends[tick - 1]]
        )
        or not np.array_equal(
            np.minimum(a.tape.unsealed, tick + 1), np.minimum(b.tape.unsealed, tick + 1)
        )
        or not np.array_equal(a.events[a.events < us], b.events[b.events < us])
    ):
        raise ValueError("Incompatible mechanical prefix")
    n = a.cloud.end
    if b.source.end(us * 1e-6) != n or any(
        not np.array_equal(getattr(a.source, k)[:n], getattr(b.source, k)[:n])
        for k in (
            "time_s",
            "position_mm",
            "velocity_mm_s",
            "density",
            "volume_mm3",
            "phase",
            "diameter_mm",
        )
    ):
        raise ValueError("Different release history")


def branch(src, tape):
    a = src.bath
    if not (
        tape.access
        and a.tape.access
        and a.resolution.feedback
        and a.tape.wash_tick == tape.wash_tick
        and src.until == a.total
        and not src.done
        and a.cloud.history.size == 1
    ):
        raise ValueError(
            "Branch requires an ongoing /3 clock study without replay capture"
        )
    # Future release, actuator poses and unsealing clocks belong to the
    # destination. No reference or mutable CUDA graph crosses the fork.
    dst = Lavage(tape, resolution=a.resolution, device=a.fluid.device)
    b = dst.bath
    check_prefix(a, b)
    _values(
        a,
        b,
        "elapsed_us flux_ml max_relative max_div peak_iterations restarts over solves last stamp wall",
    )
    af, bf = a.fluid, b.fluid
    _values(
        af,
        bf,
        "first revision bc peak flux iterations restarted water_mm3 changed skip theta last_dt",
    )
    _arrays(
        af,
        bf,
        "solid kind section face velocity star target phi previous_phi counts flowmeter inverse viscosity properties before",
    )
    _arrays(a.inlet, b.inlet, "kind")
    ap, bp = a.cloud, b.cloud
    _values(ap, bp, "previous_tip revision end time_us")
    _arrays(ap, bp, "counter bed hindrance")
    for key in ("position", "velocity", "status", "changed", "shift"):
        wp.copy(getattr(bp, key), getattr(ap, key), count=ap.end)
    for old, new in zip(ap.paths, bp.paths, strict=True):
        wp.copy(new, old)
        if ap.route is old:
            bp.route = new
    ak, bk = a.packing, b.packing
    _arrays(ak, bk, "stats moved")
    wp.copy(
        bk._history.hits, ak._history.hits, count=ap.end * ak._history.hits.shape[1]
    )
    _arrays(ak.concentration, bk.concentration, "total suspended")
    _values(src, dst, "action tau transmission on_s")
    _values(src.meter, dst.meter, "reference half_tau cover_tau")
    if src.half_seed != dst.half_seed or not np.array_equal(
        src.meter.selected[: ap.end], dst.meter.selected[: ap.end]
    ):
        raise ValueError("Incompatible optical diagnostics")
    _values(src.motion, dst.motion, "i goal tool active_s occluded_s stock")
    # Reconstruct the roof from the destination tape if the tube lowers.
    _arrays(src.meter, dst.meter, "ledge tau coat aux weight")
    return dst
