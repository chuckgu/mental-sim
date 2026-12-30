"""Numerical controls for the coupled tissue response. See FLEXION.md."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Control:
    case: str
    period_us: int
    closed: bool = False

    @property
    def key(self):
        return f"{self.case}-{self.period_us}" + ("-closed" if self.closed else "")


def additions():
    for name in ("burr-dura", "burr-ligament", "burr-dura-blood", "tube-dura"):
        yield Control(name, 1000)
    for tick in (2000, 1000):
        yield Control("tube-dura", tick, closed=True)
