"""Isolate the effect of a pressure difference over an exposed patch."""

from dataclasses import dataclass

# Experimental increments, not an operating range.
STAGES = ((0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0), (-0.25, -0.5, -1.0, -2.0, -4.0))


@dataclass(frozen=True, slots=True)
class PatchCase:
    tissue: str
    kpa: float = 100.0
    slack: float | None = None
    centre: tuple = (0.0, 0.0)


def design():
    for centre in ((0.0, 0.0), (0.4, 0.5)):
        for slack in (None, 0.0, 0.01, 0.03):
            yield PatchCase("dura", slack=slack, centre=centre)
        for kpa in (100.0, 49.5, 82.7):
            yield PatchCase("ligament", kpa=kpa, centre=centre)
