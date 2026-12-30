"""One perfused insert with stationary bipolar power and a mobile contact.

Pressing is a prescribed closure height, not a prediction of contact force.
The moving tool is never energized. Power and pressure are independently
commanded, and unloading the outlet gates is an examiner-only calculation.
"""

from dataclasses import dataclass
import math

import numpy as np

from .coagulation import Readout
from .hemostasis import ThermalWindow
from .hydraulics import Supply
from .probe_path import TARGETS
from .rf_contact import ContactMap
from .rf_domain import Tip
from .rf_exchange import Electrical
from .rf_media import FAT_S_M
from .rf_phase import Mixture
from .thermal_fixture import Fixture
from .window import PROBE, MAX_SPEED

ENGINE = "atlas-l4-hemostasis/2"


@dataclass(frozen=True, slots=True)
class Parameters:
    shape: str = "split"
    gap_mm: float = 4 / 3
    saline_c: float = 25.0
    fat_s_m: float = FAT_S_M
    resolution: int = 12

    def __post_init__(self):
        Tip(self.shape, 0.0)
        if (
            not 2 / 3 <= self.gap_mm <= 3
            or not 20 <= self.saline_c <= 37
            or not math.isfinite(self.fat_s_m)
            or self.fat_s_m <= 0
            or type(self.resolution) is not int
            or self.resolution not in (3, 6, 12)
        ):
            raise ValueError("Invalid perfused electrode setting")


class RFWindow(ThermalWindow):
    carrier_type = Mixture
    exchange_type = Electrical

    def __init__(self, *args, **kwargs):
        self.closure_mm = 0.0
        self._patch = None
        self._level = None
        super().__init__(*args, **kwargs)

    def occupied(self, stock):
        base = super().occupied(stock)
        if self._patch is None or not self._patch.members.size:
            return base
        return base | self._patch.blocked

    def mount(self, setting=Parameters()):
        if (
            not isinstance(setting, Parameters)
            or self.registered is not None
            or self.backing is None
            or self.current not in TARGETS.values()
        ):
            raise ValueError(
                "An unmounted, supported insert under the seated electrode is required"
            )
        ratio = self.water.box.pitch * setting.resolution
        factor = round(ratio)
        if not factor or abs(factor - ratio) > 1e-10:
            raise ValueError("Refine the electrical grid by an integer factor")
        self.refresh()
        g = Fixture.make(
            self.water.box,
            self.access.stock,
            self.vents.sheet,
            self.insert.sites,
            setting.gap_mm,
        )
        self.blood.warm(setting.saline_c)
        self.transfer = self.exchange_type(
            self.blood,
            g.labels,
            diameter_mm=2 * PROBE,
            factor=factor,
            fat_s_m=setting.fat_s_m,
        )
        self.reader = Readout(g.ring, shift=g.pad, device=self.water.device)
        self.registered = g
        self.insert.fixed = True
        self.setup = setting
        self.engage()

    def _seat(self, exact):
        g = self.registered
        if g is None or self.current not in TARGETS.values():
            raise ValueError("Electrode must be seated at a registered site")
        p = self._patch
        height = self.closure_mm
        # No current while moving. Rasterize the hydraulic boundary only
        # when the top plane crosses a cell. At power-on always use the
        # exact requested position on the finer electrical grid as well.
        top = self.current.tip_mm[2] + height - PROBE
        level = (height > 0, int(np.searchsorted(g.z, top, side="right")))
        if (
            self._loaded == self.current
            and p is not None
            and self._level == level
            and (not exact or p.tip.closure_mm == height)
        ):
            return
        patch = ContactMap.at(g, self.current.tip_mm, Tip(self.setup.shape, height))
        changed = (p is None and patch.members.size) or (
            p is not None and not np.array_equal(p.blocked, patch.blocked)
        )
        self._patch = patch
        if changed:
            self._last_pose = None
        self.refresh()
        self.transfer.attach(patch)
        if self.transfer.field.maximum_dt < self.dt:
            raise RuntimeError("Thermal interval too long for this contact")
        self._level = level
        self._loaded = self.current

    def engage(self):
        self._seat(True)

    def move(self, contact, feed=Supply(), *, power_w=0.0, closure_mm=None):
        h = self.closure_mm if closure_mm is None else closure_mm
        seated = (
            self.registered is not None
            and self.current == contact
            and contact in TARGETS.values()
        )
        if (
            type(h) not in (int, float)
            or not 0 <= h <= PROBE
            or abs(h - self.closure_mm) > MAX_SPEED * self.dt + 1.0e-10
            or not 0 <= power_w <= 40.0
            or (power_w and h != self.closure_mm)
            or (not seated and (power_w or self.closure_mm or h))
        ):
            raise ValueError(
                "Release before moving, respect the guide speed and heat only at rest"
            )
        if h != self.closure_mm:
            self.closure_mm = float(h)
            self._seat(False)
        if self._patch is not None and contact != self.current:
            self._patch = None
            self._level = None
            self._loaded = None
            self.transfer.attach(None)
        return super().move(contact, feed, power_w=power_w)

    def unload(self):
        r = super().unload()
        r.update(engine=ENGINE, closure_mm=self.closure_mm)
        if self.transfer is not None:
            r.update(
                current=self.transfer.audit(), electrical_j=self.transfer.field.input_j
            )
        return r
