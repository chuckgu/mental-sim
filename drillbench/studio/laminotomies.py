"""All versions of l4-laminotomy, by name, by hidden case and by stored record."""

from . import laminotomy as one
from . import laminotomy_four as four
from . import laminotomy_three as three
from . import laminotomy_two as two
from . import directives
from .live import Motion
from .occult import Control
from .wound import Lesion

_ALL = one, two, three, four
TASKS = {m.TASK: m.Laminotomy for m in _ALL}
DIRECTIVES = {m.TASK: getattr(m, "DIRECTIVES", directives.DIRECTIVES) for m in _ALL}
_CASES = {m.Case: m for m in _ALL}


def version(case):
    """The version of the task that this hidden case belongs to."""
    return _CASES[type(case)].Laminotomy


def begin(case, **settings):
    """An episode of that version."""
    return version(case)(case, **settings)


def recall(stored):
    """The hidden case of a record, of any version."""
    values = dict(stored, lesion=Lesion(**stored["lesion"]))
    if "hold_mmhg" in stored:
        return three.Case(**dict(values, vein_mm=tuple(stored["vein_mm"])))
    if "breath_mm" in stored:
        return four.Case(**values)
    return (two.Case if "powder" in stored else one.Case)(**values)


def order(stored):
    """The command of a record, of any version."""
    arm, water = dict(stored["arm"]), dict(stored["water"])
    if arm["target_mm"] is not None:
        arm["target_mm"] = tuple(arm["target_mm"])
    water["mouth_mm"] = tuple(water["mouth_mm"])
    moves = four.Motion if "follow" in arm else Motion
    kind = three.Command if "wax" in stored else one.Command
    more = {k: stored[k] for k in ("wax",) if k in stored}
    return kind(moves(**arm), Control(**water), stored["note"], **more)
