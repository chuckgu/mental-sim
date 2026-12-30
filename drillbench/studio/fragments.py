"""Weighted size spectra. The unresolved fracture shares are assumptions.

The cutter uses the realised bite as well as the nominal feed per tooth.
Trabecular struts, overloaded patches and thin plates need not be the size
of a single cutter pass. See docs/product/research/CUT.md for provenance.
"""

from dataclasses import dataclass
import math

from .cut import Layer, Mechanism

# The projected splash median defines a reporting threshold only.
COARSE_MM = math.sqrt(4 * 0.125 / math.pi)


def chip_um(feed_mm_s, rpm, edges):
    if (
        not math.isfinite(feed_mm_s)
        or feed_mm_s < 0
        or not math.isfinite(rpm)
        or rpm < 0
        or type(edges) is not int
        or edges < 1
    ):
        raise ValueError("Invalid feed, spindle speed or number of edges")
    return 60000 * feed_mm_s / (rpm * edges) if rpm else 0.0


def regime(bite_um):
    if not math.isfinite(bite_um) or bite_um < 0:
        raise ValueError("Invalid bite")
    if bite_um < 10:
        return Mechanism.ABRASION
    if bite_um <= 125:
        return Mechanism.CHIP
    if bite_um <= 150:
        return Mechanism.MIXED
    return Mechanism.CRACK


def plate_failure(load_n, thickness_mm, span_mm, width_mm, strength_mpa=134.0):
    """Cantilever screen: bending stress in N/mm² (MPa), not a clinical limit."""
    if (
        not all(
            map(math.isfinite, (load_n, thickness_mm, span_mm, width_mm, strength_mpa))
        )
        or load_n < 0
        or min(thickness_mm, span_mm, width_mm, strength_mpa) <= 0
    ):
        raise ValueError("Invalid plate or load")
    return 6 * load_n * span_mm >= strength_mpa * width_mm * thickness_mm**2


@dataclass(frozen=True, slots=True)
class Bin:
    mode: Mechanism
    diameter_mm: float
    volume_fraction: float


@dataclass(frozen=True, slots=True)
class Spectrum:
    bins: tuple[Bin, ...]

    def share(self, mode):
        return sum(item.volume_fraction for item in self.bins if item.mode == mode)

    @property
    def coarse(self):
        return sum(
            item.volume_fraction for item in self.bins if item.diameter_mm >= COARSE_MM
        )


@dataclass(frozen=True, slots=True)
class FragmentLaw:
    # L1-L5 vertebral body micro-CT means, assumed for the posterior fixture.
    thickness_mm: float = 0.2607
    spacing_mm: float = 0.9844
    # Hypotheses, not measured proportions.
    strut_limit: float = 0.60
    overload_limit: float = 0.30

    def __post_init__(self):
        if any(not 0 <= v <= 1 for v in (self.strut_limit, self.overload_limit)) or any(
            not math.isfinite(v) or v <= 0 for v in (self.thickness_mm, self.spacing_mm)
        ):
            raise ValueError("Invalid fragment law")

    @property
    def strut_mm(self):
        # Sphere with the volume of a cylinder of thickness d and span L.
        return math.cbrt(1.5 * self.thickness_mm**2 * self.spacing_mm)

    def spectrum(self, layer, nominal_um, *, impact_um=0.0, plate_mm=0.0):
        """Volume quadrature conditional on positive removal, never count shares.

        impact_um is the extra unresolved bite from approach, tracking overshoot
        or an uncut ledge. A bounded subgrid tail represents intermittent local
        overload. No random pulse is applied to the robot.
        """
        layer = Layer(layer)
        mode = regime(nominal_um)
        if any(not math.isfinite(v) or v < 0 for v in (impact_um, plate_mm)):
            raise ValueError("Invalid engagement")
        if plate_mm > 0:
            return Spectrum(
                (
                    Bin(
                        Mechanism.PLATE,
                        math.cbrt(1.5 * plate_mm * self.spacing_mm**2),
                        1.0,
                    ),
                )
            )
        bite = nominal_um + impact_um
        # At most one strut fraction and one overload fraction of the remainder.
        porous = (1.0, 0.5, 0.0)[layer]
        strut = porous * self.strut_limit * (0.5 + 0.5 * bite / (10 + bite))
        overload = (1 - strut) * self.overload_limit * (bite / (25 + bite)) ** 2
        rest = 1 - strut - overload
        d = self.strut_mm
        # Overload flakes have a dimension set by the failed patch. The size
        # of a normal chip is allowed to grow with the uncut thickness.
        chip = min(0.35, math.sqrt(max(nominal_um, 1.0) * 0.25 * 1e-3))
        coarse = math.cbrt(1.5 * self.thickness_mm * self.spacing_mm**2)
        parts = [(Mechanism.STRUT, d, strut), (Mechanism.OVERLOAD, coarse, overload)]
        if mode == Mechanism.ABRASION:
            parts.extend([(mode, 0.015, rest * 0.65), (mode, 0.055, rest * 0.35)])
        elif mode == Mechanism.CHIP:
            parts.extend(
                [(mode, chip, rest * 0.8), (Mechanism.ABRASION, 0.035, rest * 0.2)]
            )
        else:
            crack = min(1.0, max(0.0, (nominal_um - 125.0) / 25.0))
            parts.extend(
                [
                    (Mechanism.CRACK, coarse, rest * crack),
                    (Mechanism.MIXED, chip, rest * (1 - crack)),
                ]
            )
        return Spectrum(tuple(Bin(m, size, f) for m, size, f in parts if f > 0))
