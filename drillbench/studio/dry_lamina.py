"""CT-derived specimens for CPU practice. Only the noisy reading reaches the arm."""

from contextlib import chdir
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import dry, laminotomy as task, laminotomy_four as four
from .embed import GAPS, Phantom
from .fluted import SPACED
from .lamina import Experiment, TOP, RADIUS
from scripts.research import demos, laminar_measure, laminotomy_exam as exam
from scripts.research import laminotomy_laminae as shapes, laminotomy_sight as sight

ROOT = Path(__file__).resolve().parents[2]
DEG, MM = shapes.OFF
LENSES = tuple(sight.LENS)
SOURCE = dict(
    **laminar_measure.ATTRIBUTION,
    geometry="L4 local planes fitted to VerSe 2020 laminae, normal to the outer face",
)
LICENSE = "CC BY-SA 4.0"


@dataclass(frozen=True, slots=True)
class Reading:
    """In the CT frame of the groove. Both angles describe the inner face."""

    thickness_mm: float
    across_deg: float
    along_deg: float

    @classmethod
    def exact(cls, place):
        return cls(place.thickness_mm, *place.angles())


@dataclass(frozen=True, slots=True)
class Specimen:
    condition: four.Case
    place: shapes.Place
    reading: Reading


def catalog():
    """The research reader uses repo-relative paths. Load development only."""
    with chdir(ROOT):
        data = shapes.places("development")
    return {p.site: p for p in data}


def read_ct(place, label):
    """Independent, bounded errors for thickness and both signed angles."""

    def error(field, bound):
        u = exam.number(demos.KEY, "CT/1", label, place.site, field)
        return (2 * u - 1) * bound

    return Reading(
        place.thickness_mm + error("thickness", MM),
        place.across_deg + error("across", DEG),
        place.along_deg + error("along", DEG),
    )


def draw(cases, site, train):
    places = catalog()
    if site is not None and site not in places:
        raise ValueError("Choose a development site listed by --laminae")
    if site is None and train is None:
        raise ValueError("Choose a lamina or a training draw")
    # In blocks of fourteen, draw every site once. Filtering labels never
    # changes which case received a particular shape or reading.
    found = []
    for label, case in cases:
        if site is None:
            block, index = divmod(int(label[1:].split(".")[0]) - 1, len(places))

            def pick(k):
                return exam.number(demos.KEY, "lamina/1", train, block, k)

            place = places[sorted(places, key=pick)[index]]
        else:
            place = places[site]
        reading = read_ct(place, f"{train or 'practice'}/{label}")
        found.append((label, Specimen(case, place, reading)))
    return found


class View(sight.Lens):
    def read(self, below):
        area = self(tool=True)
        return dry.Seen(area, below if area > dry.IDENTIFY_MM2 else None)


class Lamina(dry.Dry):
    """Keep the live /4 arm in the bone frame. Score along the inner normal."""

    def __init__(self, specimen, *, lens="tail", fast=True):
        self.specimen = specimen
        self.sample = specimen.place.sample()
        self.normal = self.sample.normals[1]
        super().__init__(specimen.condition, fast=fast)
        self.lens = View(self.machine.world, self.sample, sight.LENS["tail"])
        self.choose_lens(lens)
        self.first_seen_s = self.first_open_s = None
        self.max_seen_mm2 = 0.0

    def _specimen(self, case):
        return Experiment(lamina=self.sample, fluted_law=SPACED)

    def _robot(self, case, **settings):
        robot = super()._robot(case, **settings)
        # As on the flat task, trigger 'thin' relative to the central thickness.
        robot.thickness = self.sample.thickness
        return robot

    def choose_lens(self, lens):
        if self.done or self.entry.bath.elapsed_us or lens not in LENSES:
            raise ValueError("Choose tail or head on the first decision only")
        self.position = lens
        self.lens.place = sight.LENS[lens]

    def reach(self, tip):
        """Signed reach of a sphere past a plane, in mm. Tip is its centre."""
        return RADIUS - (tip @ self.normal + self.sample.thickness * self.normal[2])

    def _watch(self):
        s = self.machine.tape.trial.samples[self._watched :]
        self._watched += len(s)
        if not len(s):
            return
        tip = s["tip_mm"] - TOP
        past = self.reach(tip)
        turning = s["rpm"] > task.TURNING_RPM
        hits = np.flatnonzero(past >= GAPS[self._case.below])
        side = Phantom.aside(tip)
        # Contact stops the attempt even with the spindle off. Do not
        # include the rest of the 100 ms command in peak penetration.
        stop = len(s)
        if len(hits) or side is not None:
            i, kind = min(
                (int(hits[0]) if len(hits) else len(s), "tissue_contact"),
                (side if side is not None else len(s), "side_contact"),
            )
            self._contact = (
                kind,
                float(s["time_s"][i]),
                bool(turning[i]),
                float(s["load_n"][i]),
            )
            stop = i + 1
        active = past[:stop][turning[:stop]]
        if len(active):
            deep = float(active.max())
            self._deep_mm = deep if self._deep_mm is None else max(self._deep_mm, deep)

    def observe(self):
        o = super().observe()
        # Keep evidence of an opening hidden from the lens. Only count
        # observations on which the operator could still have acted.
        if not self.done:
            self.max_seen_mm2 = max(self.max_seen_mm2, o.seen.area_mm2)
            if o.seen.tissue and self.first_seen_s is None:
                self.first_seen_s = o.time_s
            if self.first_open_s is None and self.opened_mm2 >= self.plan.need_mm2:
                self.first_open_s = o.time_s
        return o

    def result(self):
        result = super().result()
        return dict(
            result,
            lamina=self.specimen.place.site,
            lens=self.position,
            ct=asdict(self.specimen.reading),
            actual=asdict(Reading.exact(self.specimen.place)),
            first_seen_s=self.first_seen_s,
            first_open_s=self.first_open_s,
            max_seen_mm2=self.max_seen_mm2,
            source=SOURCE,
            license=LICENSE,
        )
