"""Fixed policies for l4-bleed/2. No policy constructor takes a fixture."""

from collections import deque
from dataclasses import asdict, dataclass
from itertools import pairwise

from drillbench.studio.bleed import reference
from drillbench.studio.occult import (
    Control,
    Observation,
    Pressure,
    OUTLETS,
    OFFSETS_MS,
    Scenario,
    finish,
)
from drillbench.studio.wound import Lesion
from .pressure_hold import Hold
from .occult_area import PRIMARY_S, FINAL_S, Occlusion

SOURCES = (8.3, 28.0, 49.1)
POLICIES = ("fixed50", "fixed75", "colour50", "colour60", "hold")
ENDINGS = ("image", "release", "refer")
ALL_ENDINGS = (*ENDINGS, "area")


@dataclass(frozen=True, slots=True)
class Fixture:
    """The source names the wet member of a clock pair, including its dry control."""

    r_out: float
    source: float
    dry: bool

    @property
    def label(self):
        suffix = "dry" if self.dry else "vein"
        return f"{self.r_out:.3f}-{self.source:.1f}-{suffix}"

    def scenario(self):
        shift = SOURCES.index(self.source) - OUTLETS.index(self.r_out)
        clock = OFFSETS_MS[shift % len(OFFSETS_MS)]
        lesion = Lesion(8.3, k=3.0e-5, vein=False) if self.dry else Lesion(self.source)
        return Scenario(self.r_out, lesion, clock)


def fixtures():
    for r in OUTLETS:
        for p in SOURCES:
            for dry in (False, True):
                yield Fixture(r, p, dry)


def red(o):
    r, g, _ = o.transmission_rgb
    return g < 0.90 * r


def classify(tail):
    if len(tail) == 4 and all(
        abs(b.time_s - a.time_s - 0.1) < 1.0e-8 for a, b in pairwise(tail)
    ):
        if all(o.transmission_rgb[1] >= 0.90 for o in tail):
            return finish("dry")
        if all(red(o) for o in tail):
            return finish("bleeding")
    return finish("unchecked")


class Policy:
    """A causal public callback. 'wait' is the additional same-time control."""

    def __init__(self, strategy, ending="release", *, rule=None):
        if strategy not in POLICIES or (
            ending not in ALL_ENDINGS and (strategy, ending) != ("fixed50", "wait")
        ):
            raise ValueError("Unknown strategy or ending")
        if rule is not None and ending != "area":
            raise ValueError("Spatial rule is only valid for the area procedure")
        if ending == "area" and rule is None:
            from .occult_fit import frozen

            rule = frozen()
        self.occlusion = Occlusion(rule) if ending == "area" else None
        self.strategy = strategy
        self.ending = ending
        self.tail = deque(maxlen=4)
        self.open_loop = reference("sweep", vacuum=-20.0)
        self.feedback = Hold() if strategy == "hold" else None
        self.mode = "pressure" if self.feedback else "rgb"
        self.since = None
        self.shut = False

    def __call__(self, o):
        if type(o) is not (Pressure if self.feedback else Observation):
            raise ValueError("Unexpected instrument")
        self.tail.append(o)
        if o.time_s >= PRIMARY_S:
            if self.occlusion:
                self.occlusion.update(o)
                if o.time_s >= FINAL_S:
                    return self.occlusion.report()
            if self.ending == "refer":
                return finish("bleeding")
            if self.ending == "image" or o.time_s >= FINAL_S:
                return classify(self.tail)
            if self.ending in ("release", "area"):
                return Control(
                    irrigation=False,
                    valve=False,
                    height_cm=o.height_cm,
                    mouth_mm=o.mouth_mm,
                    vacuum_mmhg=o.vacuum_mmhg,
                )

        if self.feedback:
            return Control(**asdict(self.feedback(o)))
        if self.strategy in ("colour50", "colour60"):
            if not red(o):
                self.since = None
            elif self.since is None:
                self.since = o.time_s
                self.shut = True
        handoff = self.since is not None and o.time_s - self.since >= 3.0 - 1.0e-8
        height = 50.0
        if self.strategy == "fixed75":
            height = 75.0
        elif self.strategy == "colour60" and self.shut:
            height = 60.0
        return Control(
            hemostasis=handoff,
            mouth_mm=self.open_loop.goal(o.time_s),
            vacuum_mmhg=-20.0,
            valve=not self.shut,
            height_cm=height,
        )
