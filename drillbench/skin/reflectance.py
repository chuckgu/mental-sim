"""White-light, hemispherical diffuse reflectance at normal incidence.

Convert spectrally resolved reflection, never tissue IDs, into sRGB.
The camera is a hemispherical collector with no specular component.
"""

from dataclasses import dataclass
import numpy as np
from .photons import Beam


# CIE 1931 2° functions (10.25039/CIE.DS.xvudnb9b) and CIE D65.
# Numerical projection derived under CC BY-SA 4.0. See SKIN_LIGHT.md.
# Integrate piecewise-linear hat functions on this grid times D65 times
# the matching functions from 360 through 830 nm at 1 nm, with constant
# end bands. Transform XYZ to linear sRGB and normalise a white diffuser.
KNOTS = (460, 500, 532, 550, 585, 595, 600, 630, 650, 694)
WEIGHTS = np.array(
    [
        [0.02974882, -0.05644800, 0.96379368],
        [-0.21404740, 0.22450763, 0.14526810],
        [-0.19193571, 0.33880301, -0.02201651],
        [0.04934980, 0.33597963, -0.04094686],
        [0.28102877, 0.17019028, -0.02663021],
        [0.14490735, 0.02090380, -0.00550116],
        [0.35604282, 0.00366662, -0.00762620],
        [0.36879485, -0.02037576, -0.00491968],
        [0.14510150, -0.01394844, -0.00120152],
        [0.03100921, -0.00327877, -0.00021964],
    ]
)


@dataclass(frozen=True)
class Reflectance:
    wavelengths_nm: tuple[int, ...]
    pixel_mm: tuple[float, float]
    diffuse: np.ndarray
    specular: float
    energy: tuple[dict, ...]
    seed: int | None = None

    def integrated(self, width):
        """Combine square groups of detector pixels in linear spectral space.

        Only whole groups are allowed, preserving the complete field of
        view and total reflected energy. No colour or tissue priors.
        """
        n, y, x = self.diffuse.shape
        if not isinstance(width, int) or width < 1 or y % width or x % width:
            raise ValueError("Detector grouping must divide both dimensions")
        if width == 1:
            return self
        bands = self.diffuse.reshape(n, y // width, width, x // width, width).mean(
            (2, 4)
        )
        pixel = tuple(h * width for h in self.pixel_mm)
        return Reflectance(
            self.wavelengths_nm, pixel, bands, self.specular, self.energy, self.seed
        )

    @property
    def linear(self):
        w = np.asarray(self.wavelengths_nm)
        visible = (w >= KNOTS[0]) & (w <= KNOTS[-1])
        if not np.any(visible):
            raise ValueError("No visible bands")
        basis = np.array(
            [np.interp(KNOTS, w[visible], e) for e in np.eye(visible.sum())]
        )
        return np.einsum("byx,bc->yxc", self.diffuse[visible], basis @ WEIGHTS)

    @property
    def rgb(self):
        c = np.clip(self.linear, 0.0, 1.0)
        encoded = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
        return np.rint(255 * encoded).astype(np.uint8)


def picture(run, wavelengths_nm, rays, seed, *, paired=True):
    """Same mesh, kinetics and Fresnel exits as the treatment photons.

    The probe is virtual: the hypothetical incident one joule per cm²
    never enters the thermal clock, the heat source, or the exposure count.
    Paired photos use the same null-collision rates across thermal states.
    With equal seeds a path away from any change replays exactly.
    """
    nm = tuple(sorted(wavelengths_nm))
    if not nm or len(set(nm)) != len(nm):
        raise ValueError("Specify distinct wavelengths")
    bands = []
    ledger = []
    for i, w in enumerate(nm):
        light = run._optics(w, paired=paired).shoot(
            Beam(1.0, 1.0),
            rays,
            seed=(seed + i) % (1 << 31),
            flood=True,
            surface_only=True,
            paired=paired,
            sides=run.sides,
        )
        ledger.append(light.fractions())
        pixel_cm2 = np.prod(light.pixels_mm) * 0.01
        bands.append(light.reflected_j / pixel_cm2)
    return Reflectance(
        nm, light.pixels_mm, np.stack(bands), ledger[0]["specular"], tuple(ledger), seed
    )
