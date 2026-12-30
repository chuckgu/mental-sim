"""Perfused two-outlet ligament experiment with electrical power in watts.

The insert is mechanically seated before repeated contacts. The fixture
is experimental. Its pressure release readout is for scoring only.
"""

from dataclasses import asdict, dataclass
import numpy as np

from .window import ChamberInsert, PROBE
from .hydraulics import Supply
from .current import FREE
from .coagulation import Vessels, Readout
from .enthalpy import Carrier
from .heat_transfer import Exchange
from .thermal_fixture import Fixture, support
from .thermometry import Tissue, Electrode

ENGINE = "atlas-l4-hemostasis/1"


@dataclass(frozen=True, slots=True)
class Setting:
    gap_mm: float = 4 / 3
    saline_c: float = 25.0
    tip: Electrode = Electrode(radius_mm=PROBE)
    covered: bool = True

    def __post_init__(self):
        if (
            not 2 / 3 <= self.gap_mm <= 3.0
            or not 20.0 <= self.saline_c <= 37.0
            or self.tip.radius_mm != PROBE
            or type(self.covered) is not bool
        ):
            raise ValueError("Unsupported thermal fixture")


class Mounted(Vessels):
    fixed = False

    def step(self, contact, dt):
        if not self.fixed:
            return super().step(contact, dt)
        if contact.mode != "probe":
            raise ValueError("No incision after securing the insert")
        # This coupon constrains the cut seam. Registration and branch
        # locations are constant. The tool still displaces moving liquid.
        return (0.0, 0.0, 0.0)


class ThermalWindow(ChamberInsert):
    """Motion and heat are advanced together on each accepted pressure interval."""

    insert_type = Mounted
    carrier_type = Carrier
    stop_at_air = True

    def __init__(self, access, *, backed=True, **kwargs):
        self.backing = support(access.box) if backed else None
        self.setup = None
        self.registered = None
        self.transfer = None
        self.heating_s = 0.0
        self.clock_s = 0.0
        self._last_pose = None
        self._loaded = None
        super().__init__(access, **kwargs)

    def occupied(self, stock):
        if self.backing is None:
            return stock
        if np.any(self.vents.instrument & self.backing):
            raise ValueError("Instrument has reached the rigid support")
        return stock | self.backing

    def refresh(self):
        # After mounting, reuse the identical boundary while the tool
        # remains fixed. Recompute pressure every interval regardless.
        if self.registered is not None and self.current == self._last_pose:
            return
        super().refresh()
        self._last_pose = self.current

    def mount(self, setting=Setting(), *, track_heat=True):
        """Lock the geometry once, after cutting. The two outlets may still be covered."""
        if self.registered is not None or self.backing is None:
            raise RuntimeError("Expected an unmounted supported insert")
        if self.current.mode != "probe":
            raise ValueError("Use the bipolar probe before mounting")
        self.refresh()
        g = Fixture.make(
            self.water.box,
            self.access.stock,
            self.vents.sheet,
            self.insert.sites,
            setting.gap_mm,
        )
        phase = g.load(self.current, setting.tip, self.water.kind.numpy() == FREE)
        self.registered = g
        self.setup = setting
        self.insert.fixed = True
        if track_heat:
            self.blood.warm(setting.saline_c)
            self.transfer = Exchange(
                self.blood, g.labels, diameter_mm=2 * setting.tip.radius_mm
            )
            self.reader = Readout(g.ring, shift=g.pad, device=self.water.device)
            self._apply(phase)

    def _apply(self, phase):
        self.transfer.source(phase.tissue, phase.liquid, self.setup.tip.share)
        self.transfer.cover(phase.cover if self.setup.covered else None)
        self._loaded = self.current

    def engage(self):
        """Set the same contact mask for a pulse or a zero-current sham."""
        if self.registered is None:
            raise RuntimeError("Unregistered electrode")
        if self._loaded == self.current:
            return
        if self._last_pose != self.current:
            self.refresh()
        phase = self.registered.load(
            self.current, self.setup.tip, self.water.kind.numpy() == FREE
        )
        if self.transfer is not None:
            self._apply(phase)

    def move(self, contact, feed=Supply(), *, power_w=0.0):
        t = self.transfer
        if not 0.0 <= power_w <= 40.0 or power_w and t is None:
            raise ValueError("Unsupported power or missing thermal domain")
        if power_w:
            if self.current != contact:
                raise ValueError("Electrical output requires a stationary tip")
            self.engage()
        q = super().move(contact, feed)
        if t is not None and q.dt_s > 0.0:
            if self._loaded is not None and self._loaded != contact:
                self._loaded = None
                t.cover(None)
            t.advance(q.dt_s, power_w)
            self.clock_s += q.dt_s
            if power_w > 0:
                self.heating_s += q.dt_s
            if self.heating_s > 0:
                # Explicit feedback. Use this dose in the next hydraulic interval.
                self.insert.attenuate(self.reader.sample(t.field.omega))
        return q

    def unload(self):
        """Leave the live circulation unchanged. Lift both gates in the scoring copy."""
        rates = self.insert.unloaded()
        r = dict(
            engine=ENGINE,
            latent_bleed_ml_min=float(rates.sum()),
            unloaded_ends_ml_min=rates.tolist(),
            patency=self.insert.patency.tolist(),
            thermal_s=self.clock_s,
            powered_s=self.heating_s,
        )
        if self.transfer is None:
            return r
        report = self.transfer.report()
        q = self.transfer.field
        g = self.registered
        damage = q.dose.numpy()
        nerve = damage[g.labels == Tissue.NERVE]
        if not np.isfinite(nerve).all():
            raise FloatingPointError("Invalid neural exposure")
        nerve_dose = float(nerve.max())
        omega = q.omega.numpy()
        remaining = g.ring.remaining(omega[:, :, g.pad :])
        if not np.allclose(remaining, self.insert.patency, rtol=0.0, atol=1.0e-12):
            raise RuntimeError("Outlet response is out of sync")
        r.update(
            energy=asdict(report),
            electrical_j=report.tissue_j + report.saline_j,
            heat_error=report.relative,
            nerve_dose=nerve_dose,
            exposure=bool(nerve_dose >= 1.0),
            gap_mm=g.gap_mm,
            grid_gap_mm=g.grid_gap_mm,
            ring_offset_mm=g.ring.offset_mm,
            omega_tissue_mm3=float(
                np.count_nonzero((omega >= 1.0) & (g.labels >= int(Tissue.VESSEL)))
                * g.box.pitch**3
            ),
        )
        return r
