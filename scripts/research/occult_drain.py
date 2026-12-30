"""Independent continuous and implicit solutions during the seven-second release."""

from dataclasses import dataclass
import math
from .occult_area import PRIMARY_S, FRAMES


@dataclass(frozen=True, slots=True)
class Release:
    initial: float
    r_out: float
    compliance: float
    source: float
    g: float

    @property
    def delay_s(self):
        if self.source * self.g == 0.0:
            return None
        if self.initial <= self.source:
            return 0.0
        return 60 * self.compliance * self.r_out * math.log(self.initial / self.source)

    def state(self, t, step=None):
        """Gauge pressure and emitted volume. No use of the stepper or its fluxes."""
        tau = 60 * self.compliance * self.r_out
        delay = self.delay_s
        if step is not None:
            if step <= 0 or abs(round(t / step) * step - t) > 1e-9:
                raise ValueError("Expected an integer multiple of the time step")
            decay = math.log1p(step / tau)
            if delay is not None:
                # Last implicit step with P >= source, before a positive
                # contribution is admitted at the right-hand endpoint.
                delay = math.floor(delay / (tau * decay)) * step
            rate = decay / step
        else:
            rate = 1 / tau
        if delay is None or t <= delay:
            return self.initial * math.exp(-rate * t), 0.0
        p = self.initial * math.exp(-rate * delay)
        u = t - delay
        loss = 1 / self.r_out + self.g
        steady = self.source * self.g / loss
        tau = 60 * self.compliance / loss
        rate = 1 / tau if step is None else math.log1p(step / tau) / step
        change = math.expm1(-rate * u)
        # The right-endpoint geometric sum times dt reduces to
        # tau * (1 - decay). The continuous integral has the same form.
        volume = (
            self.g * ((self.source - steady) * u + (p - steady) * tau * change) / 60
        )
        return p + (p - steady) * change, volume


def inspect(trace, circuit, lesion):
    """Compare the same stationary exposure at all 70 post-closure ticks."""
    frames = [r for r in trace if r["time_s"] >= PRIMARY_S]
    if len(frames) != FRAMES:
        raise ValueError("Incomplete release interval")
    first = frames[0]
    g = lesion["k"] * first["wall_mm2"] + int(first["vein_open"]) / lesion["resistance"]
    model = Release(
        first["pressure_mmhg"],
        circuit.r_out,
        circuit.compliance,
        lesion["pressure_mmhg"],
        g,
    )
    error = [0.0] * 4
    for i, r in enumerate(frames):
        if (
            abs(r["time_s"] - PRIMARY_S - i / 10.0) > 1e-8
            or r["wall_mm2"] != first["wall_mm2"]
            or r["vein_open"] != first["vein_open"]
            or (
                i
                and (
                    r["suction_ml_min"]
                    or r["inlet_ml_min"]
                    or r["action"]["valve"]
                    or r["action"]["irrigation"]
                )
            )
        ):
            raise ValueError("Release requires fixed exposure and two closed lines")
        pressure, ml = model.state(i / 10.0)
        discrete, dose = model.state(i / 10.0, 0.001)
        amount = r["blood_ml"] - first["blood_ml"]
        for j, (a, b) in enumerate(
            (
                (r["pressure_mmhg"], pressure),
                (amount, ml),
                (r["pressure_mmhg"], discrete),
                (amount, dose),
            )
        ):
            if not math.isfinite(a - b):
                raise ValueError("Non-finite pressure or blood volume")
            error[j] = max(error[j], abs(a - b))
    last = frames[-1]["pressure_mmhg"]
    return dict(
        intervals=len(frames) - 1,
        delay_s=model.delay_s,
        equilibrium_mmhg=model.source * g / (g + 1 / circuit.r_out),
        analytic_end_mmhg=pressure,
        analytic_blood_ml=ml,
        fraction_of_latent=max(0.0, 1 - last / model.source)
        if model.source * g
        else None,
        max_pressure_error_mmhg=error[0],
        max_blood_error_ml=error[1],
        max_integrator_error_mmhg=error[2],
        max_integrator_blood_error_ml=error[3],
    )
