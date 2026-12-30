"""Post-run perfusion diagnostics for the unpaused open-loop sweep presets."""

import numpy as np

from .bleed import GREEN
from .perfusion import PRESSURE, TASK
from .wet_replay import WetReplay

SCALARS = (
    "pressure_mmhg",
    "height_cm",
    "inlet_ml_min",
    "portal_ml_min",
    "storage_ml_min",
    "seal_mn",
    "open_fraction",
    "wall_mm2",
    "blood_ml_min",
    "blood_ml",
    "blood_suction_ml",
    "blood_portal_ml",
    "blood_storage_ml",
    "blood_liquid_ml",
    "blood_reverse_ml",
    "pressure_above_37_s",
    "blind_cutting_s",
)
VIEWS = ("field", "floor", "field_q1", "floor_q1")
MEDIA = ("dust", "blood", "combined")


class BleedReplay(WetReplay):
    """Keep the closed-loop policy interface separate from replay diagnostics."""

    control_field = "vacuum_mmhg"
    valve_field = "valve"

    def __init__(self, run, name, *, reused=False):
        s = run.summary
        if (
            s["task"] != TASK
            or s["failure"]
            or s["pause_s"]
            or s["hemostasis_s"] is not None
        ):
            raise ValueError("Replay requires a complete unpaused perfusion tape")
        super().__init__(run, name, reused=reused)
        self.overview["summary"]["saline"] = dict(
            s,
            alarm_mmhg=PRESSURE,
            after_clear_s=None
            if s["censored"]
            else s["recovery_s"] + s["off_s"] - s["cleared_s"],
        )
        # Preserve one-to-one sample indexing. Missing floor rays are masked by
        # floor_valid in the archive and are never drawn as zero in Studio.
        base = self.fluid
        extra = [(k, "<f8") for k in SCALARS] + [("vein_open", "?")]
        extra.extend(
            (f"{view}_{medium}_rgb", "<f8", (3,)) for view in VIEWS for medium in MEDIA
        )
        array = np.zeros(len(base), dtype=base.dtype.descr + extra)
        for key in base.dtype.names:
            array[key] = base[key]
        self.fluid = array
        trace = self.overview["trace"]
        for i, (raw, display) in enumerate(zip(run.trace, trace, strict=True)):
            row = array[i]
            for key in (*SCALARS, "vein_open"):
                row[key] = display[key] = raw[key]
            for view in VIEWS:
                if raw[view] is not None:
                    for medium in MEDIA:
                        row[f"{view}_{medium}_rgb"] = raw[view][medium]
            row["q1_valid"] = True
            row["transmission_q1"] = raw["field_q1"]["combined"][GREEN]
            if row["floor_valid"]:
                row["floor_visible_q1"] = raw["floor_q1"]["combined"][GREEN]
            display.update(
                vacuum_mmhg=float(row["vacuum_mmhg"]),
                valve=bool(row["on"]),
                red_pct=100 * raw["field"]["combined"][0],
                blue_pct=100 * raw["field"]["combined"][2],
                dust_pct=100 * raw["field"]["dust"][GREEN],
                blood_pct=100 * raw["field"]["blood"][GREEN],
            )
        for k in (*SCALARS, "red_pct", "blue_pct", "dust_pct", "blood_pct"):
            self.overview["fluid"][k] = [r[k] for r in trace]

        events = self.overview["events"]
        for key, label in (
            ("vein_open", "vein"),
            ("blood_ml", "bleeding"),
            ("pressure_above_37_s", "pressure"),
        ):
            at = np.flatnonzero(array[key])
            if len(at):
                i = int(at[0])
                events.append(
                    dict(
                        kind=label,
                        frame=i,
                        **{k: trace[i][k] for k in ("time_s", "pass_no", "load_n")},
                    )
                )
        events.sort(key=lambda e: e["time_s"])
