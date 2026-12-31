"""Along-groove controls that re-estimate one height, never the true transform.

All waypoint margins refer to the planned longitudinal section. The registered
height is frozen at the first accepted packet or a binary look from above.
Measurement and scoring are separate from these actions.
"""

import numpy as np

from drillbench.studio.lamina import RADIUS
from .wedge_cut import FINE, Motion, Timeout, Watch

BELIEVE_MM = 1.0
FINAL_MM = 0.45
DEVELOPMENT_MM = 0.55
INSPECTION_SECONDS = 5.4
INSPECTIONS = {"inspect02": 0.2, "inspect10": 1.0}


def margin(track, point):
    """Signed clearance in the planned longitudinal section, in mm."""
    return (
        point[2] + track.w.thickness - track.slope * point[1]
    ) / track.scale - RADIUS


class NearWall(Watch):
    """The frozen 500 Hz watch, reading the first candidate per 100 ms packet."""

    def __init__(self, track):
        super().__init__()
        self.track = track
        self.ignored = 0

    def alert(self, block):
        event = super().alert(block)
        if event is not None and margin(self.track, event.center) > BELIEVE_MM:
            self.ignored += 1
            return None
        return event


def lift(r):
    r.go(Motion(r.tip + [0.0, 0.0, 2.0], 6.5))


def _extra(r, track, start_y, level):
    a, b = (track.pose(y, level) for y in (start_y, -start_y))
    r.go(Motion(a + [0.0, 0.0, 0.6], 2.0))
    r.go(Motion(a, 1.0))
    r.go(Motion(b, 2.0))


def reset(root, track, save, *, reference=False):
    """Back off at packet arrival, then use the event pose as the new datum."""
    center = root.signal.center
    datum = margin(track, center)
    opposite = -1.5 if center[1] > 0 else 1.5
    finals = {"anchor": FINAL_MM}
    if reference:
        finals["anchor55"] = DEVELOPMENT_MM
    branch = root.fork()
    try:
        lift(branch)
        _extra(branch, track, opposite, datum - 0.15)
    except Timeout:
        for name in finals:
            save(branch, name, "stalled", reset_mm=datum)
        return
    for name, depth in finals.items():
        r = branch.fork()
        reason = "adjusted"
        try:
            _extra(r, track, -opposite, datum - depth)
            lift(r)
        except Timeout:
            reason = "stalled"
        save(r, name, reason, reset_mm=datum)


def see(world, threshold):
    """Referee response. The policy cannot see an area or choose a subregion."""
    return bool(world.area + 1e-9 >= threshold)


def _read(r, threshold):
    return see(r.world, threshold)


def inspection_depths(final_mm, reference):
    return (("", final_mm), ("_55", DEVELOPMENT_MM)) if reference else (("", final_mm),)


def inspections(
    root, track, y, save, *, observe=_read, final_mm=FINAL_MM, reference=False
):
    """Share the motion until the two binary observers disagree.

    Probe at 0.45 mm of planned stock and again every 0.30 mm down to
    -0.75 mm. Each physical round trip, with the rotor on, costs at least
    5.4 s. The measured crossing interval is one layer, not an exact height.
    """
    r = root.fork()
    r.signal = r.at_alert = None
    pending = {k: [] for k in INSPECTIONS}
    wait = 0.0
    depths = inspection_depths(final_mm, reference)

    def traverse(b, level):
        b.go(Motion(track.pose(y, level), 1.0))
        b.go(Motion(track.pose(-y, level), 2.0))

    try:
        for index, level in enumerate(FINE):
            if index:
                traverse(r, level)
                y = -y
            start = r.commands
            top = track.w.heights(0, y)[0] + RADIUS / track.w.normals[0, 2] + 1.8
            r.go(Motion(np.array([0.0, y, top]), 6.5))
            answers = {k: observe(r, INSPECTIONS[k]) for k in pending}
            probe = r.commands / 10 + wait
            r.go(Motion(track.pose(y, level), 6.5))
            seconds = (r.commands - start) / 10
            wait += max(0.0, INSPECTION_SECONDS - seconds)
            for k, ans in answers.items():
                pending[k].append(
                    dict(margin_mm=level, seen=ans, at_s=probe, motion_s=seconds)
                )
            positive = [k for k, ans in answers.items() if ans]
            if not positive:
                continue
            # Use the midpoint of the last layer. The controller has no
            # information about the magnitude or location of the aperture.
            datum = level + 0.15
            for suffix, depth in depths:
                b = r.fork()
                reason = "inspected"
                try:
                    traverse(b, datum - depth)
                    lift(b)
                except Timeout:
                    reason = "stalled"
                for k in positive:
                    save(
                        b,
                        k + suffix,
                        reason,
                        checks=pending[k],
                        wait_s=wait,
                        reset_mm=datum,
                    )
            for k in positive:
                del pending[k]
            if not pending:
                return
        lift(r)
        reason = "not_seen"
    except Timeout:
        reason = "stalled"
    for k, checks in pending.items():
        for suffix, _ in depths:
            save(r, k + suffix, reason, checks=checks, wait_s=wait, reset_mm=None)


def compare_heights(root, track, *, reference=False, trace=None):
    """Use exactly the original along-groove command stream until a decision.

    One fork initiates the scheduled inspections. The other reacts to the
    first accepted alarm. Neither fork can influence the other or the parent.
    """
    if track.mode != "along":
        raise ValueError("Height correction requires the CT longitudinal slope")
    root.watch = NearWall(track)
    results = {}
    alarm_names = ("anchor", "anchor55") if reference else ("anchor",)

    def save(r, name, reason, *, reset_mm=None, checks=(), wait_s=0.0):
        if name in results:
            raise RuntimeError("Duplicate branch")
        row = r.report(reason)
        if name != "along":
            row.update(
                reset_mm=reset_mm,
                ignored_packets=r.watch.ignored if name in alarm_names else None,
                checks=list(checks),
                wait_s=wait_s,
                total_s=row["elapsed_s"] + wait_s,
            )
        results[name] = row
        if trace is not None:
            trace(name, r.record.read())

    def heard(r):
        reset(r, track, save, reference=reference)

    y = -1.5
    try:
        for level in (*track.passes(), *FINE[:4]):
            feed = 2.5 if level >= 0.75 else 2.0
            root.go(Motion(track.pose(y, level), 1.0), branch=heard)
            root.go(Motion(track.pose(-y, level), feed), branch=heard)
            y = -y
            if level == FINE[0]:
                inspections(root, track, y, save, reference=reference)
        end = root.fork()
        try:
            lift(end)
            reason = "planned"
        except Timeout:
            reason = "stalled"
    except Timeout:
        end, reason = root, "stalled"
    end.signal = end.at_alert = None
    save(end, "along", reason)
    looks = [
        key + tag
        for key in INSPECTIONS
        for tag, _ in inspection_depths(FINAL_MM, reference)
    ]
    for name in (*alarm_names, *looks):
        if name not in results:
            # A silent watch does not magically know a hole has formed.
            save(end, name, "no_signal" if reason == "planned" else reason)
    return results
