"""Compliant lower tissue, with the same signals as the rigid-window task.

This experiment keeps integrating after touching the lower surface. Any
tool contact there still precludes success, even if it later unloads.
"""

from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from . import bleed, live
from .flex_liquid import Entry
from .flex_window import Window
from .lamina import RADIUS, TOP, Experiment, Lamina
from .laminotomy import Case, Command, Laminotomy, PLAN, TURNING_RPM
from .occult import Control, Rig
from .window_eye import WindowEye

TASK = "l4-laminotomy-contact/1"
ENGINE = "atlas-l4-compliant/2"


def events(rows, until_s):
    """Contact on accepted time steps. A valve load alone is not a touch."""
    rows = [r for r in rows if r.time_s <= until_s + 1.0e-10]
    burr = [r for r in rows if r.burr_mm2 > 0.0]
    lip = [r for r in rows if r.lip_mm2 > 0.0]
    any_contact = [r for r in rows if r.lip_mm2 > 0.0 or r.burr_mm2 > 0.0]
    return dict(
        touched=bool(any_contact),
        first_s=any_contact[0].time_s if any_contact else None,
        contact_s=math.fsum(r.dt_s for r in any_contact),
        burr_s=math.fsum(r.dt_s for r in burr),
        turning_s=math.fsum(r.dt_s for r in burr if r.rpm > TURNING_RPM),
        lip_s=math.fsum(r.dt_s for r in lip),
        max_burr_n=max((math.hypot(*r.burr_n) for r in rows), default=0.0),
        max_lip_n=max((math.hypot(*r.lip_n) for r in rows), default=0.0),
        max_lift_n=max((abs(r.lift_n) for r in rows), default=0.0),
        max_burr_mm2=max((r.burr_mm2 for r in rows), default=0.0),
        max_lip_mm2=max((r.lip_mm2 for r in rows), default=0.0),
        peak_mm=max((r.peak_mm for r in rows), default=0.0),
        overlap_mm=max((r.overlap_mm for r in rows), default=0.0),
        min_j=min((r.min_j for r in rows), default=1.0),
        max_balance_n=max((r.balance_n for r in rows), default=0.0),
        max_tissue_balance_n=max((r.tissue_balance_n for r in rows), default=0.0),
        work_n_mm=math.fsum(r.external_n_mm for r in rows),
        abs_error_n_mm=math.fsum(abs(r.work_error_n_mm) for r in rows),
    )


class WindowTask(Laminotomy):
    def __init__(self, case=Case(), *, scope=None, device=None, packets=live.PACKETS):
        if not isinstance(case, Case):
            raise ValueError("Expected a hidden case")
        self._start = perf_counter()
        self._case = case
        self._shift = np.array([0.0, 0.0, case.rise_mm])
        self.window = Window(case.thickness_mm, case.below)
        self._phantom = self.window.frame
        self.machine = self._machine(case)
        self.entry = Entry(
            self.machine,
            window=self.window,
            lesion=case.lesion,
            circuit=Rig(r_out=case.r_out),
            resolution=replace(bleed.DEFAULT_ACCESS, offset_s=case.offset_ms * 1.0e-3),
            horizon_s=PLAN.limit_s,
            device=device,
            packets=packets,
        )
        self.entry.action = Control()
        self._eye = WindowEye(self.entry.bath, self.window, scope=scope)
        self._picture = None
        self._watched = self._scored = 0
        self.report = self._contact = None
        self._deep_mm = None
        self._felt = None, 0.0
        self.trace = [self._row(Command())]

    def _machine(self, case):
        return live.Machine(
            Experiment(lamina=Lamina(thickness=case.thickness_mm)),
            start_mm=np.array(PLAN.start_mm) - self._shift,
            rpm=0.0,
        )

    def _look(self, time_s):
        if self._picture is None or self._picture[0] != time_s:
            b = self.entry.bath
            self._eye.soft = self.window.parts(b.fluid.box, b.points)
        return super()._look(time_s)

    def _watch(self):
        # The surrounding fixture stays rigid. Its side wall is still terminal.
        s = self.machine.tape.trial.samples[self._watched :]
        self._watched += len(s)
        s = s[s["time_s"] <= self.entry.bath.time_s + 1.0e-10]
        if len(s) == 0:
            return
        tip = s["tip_mm"] - TOP
        turning = s["rpm"] > TURNING_RPM
        over = RADIUS - tip[:, 2] - self._case.thickness_mm
        deep = float(over[turning].max()) if turning.any() else None
        still = float(s["load_n"][~turning].max()) if not turning.all() else 0.0
        self._felt = deep, still
        if deep is not None:
            self._deep_mm = deep if self._deep_mm is None else max(self._deep_mm, deep)
        i = self._phantom.aside(tip)
        if i is not None:
            self._contact = (
                "side_contact",
                float(s["time_s"][i]),
                bool(turning[i]),
                float(s["load_n"][i]),
            )

    def _row(self, command):
        row = super()._row(command)
        rows = self.machine.world.drive.responses
        row["deformation"] = events(rows[self._scored :], self.time_s)
        self._scored = len(rows)
        return row

    def result(self, report=None):
        r = super().result(report)
        b = self.entry.bath
        tissue = events(self.machine.world.drive.responses, self.time_s)
        tissue.update(
            peak_changed_cells=b.peak_cells,
            boundary_updates=b.changed,
            mouth_error_mm=b.mouth_error_mm,
        )
        r.update(task=TASK, engine=ENGINE, tissue=tissue, report_verdict=r["verdict"])
        if tissue["touched"]:
            r.update(harm=True, success=False, verdict="tissue_contact")
        return r
