"""l4-laminotomy/2. The saline comes from around the lens of the endoscope.

Version 1 lets it in through a side wall of the specimen, where no endoscope
does. The inlet decides how fast a deep groove clears and whether a strong bleed
can be washed away. Two more things are hidden here: where the struts of the
spongy bone lie, which the burr now meets one by one, and how fine the powder is.

What a policy receives, commands and is scored on is as in version 1.
"""

from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from . import laminotomy as first
from .cloud import MINERAL
from .fluted import SPACED
from .lamina import Experiment, Lamina
from .sheath import from_lens
from .wound import Lesion

TASK = "l4-laminotomy/2"
POWDER_MM = (0.015, 0.035, 0.055)  # what rubbing leaves, see fragments.py
FINER, COARSER = 0.5, 2.0  # the sizes are assumed, so a case may halve or double them


@dataclass(frozen=True, slots=True)
class Case(first.Case):
    """Hidden from the policy."""

    net: int = 0  # which piece of the strut net the block is cut from
    powder: float = 1.0  # size of the powder, relative to the assumed one

    def __post_init__(self):
        first.Case.__post_init__(self)
        if type(self.net) is not int or not FINER <= self.powder <= COARSER:
            raise ValueError("Outside the declared uncertainty")
        Lamina(thickness=self.thickness_mm, net=self.net)


class _Run(first._Run):
    def __init__(self, machine, *, powder, **settings):
        self.powder = powder
        super().__init__(machine, **settings)

    def _release(self, part):
        """The same mass of powder in smaller or larger grains."""
        raw = super()._release(part)
        fine = (raw.phase == MINERAL) & np.isin(raw.diameter_mm, POWDER_MM)
        return replace(
            raw, diameter_mm=np.where(fine, self.powder, 1.0) * raw.diameter_mm
        )


class Laminotomy(first.Laminotomy):
    task = TASK

    @staticmethod
    def _specimen(case):
        block = Lamina(thickness=case.thickness_mm, net=case.net)
        return Experiment(lamina=block, fluted_law=SPACED)

    @staticmethod
    def _water(case):
        return partial(_Run, jet=from_lens(), powder=case.powder)


def version(case):
    """The version of the task that this hidden case belongs to."""
    return Laminotomy if isinstance(case, Case) else first.Laminotomy


def begin(case, **settings):
    """An episode of that version."""
    return version(case)(case, **settings)


def recall(stored):
    """The hidden case of a record, of either version."""
    kind = Case if "powder" in stored else first.Case
    return kind(**dict(stored, lesion=Lesion(**stored["lesion"])))
