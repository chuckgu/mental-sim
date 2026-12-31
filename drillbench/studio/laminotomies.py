"""All versions of l4-laminotomy, by name, by hidden case and by stored record."""

from . import laminotomy as one
from . import laminotomy_three as three
from . import laminotomy_two as two
from . import directives
from .wound import Lesion

TASKS = {m.TASK: m.Laminotomy for m in (one, two, three)}
DIRECTIVES = {
    task: getattr(m, "DIRECTIVES", directives.DIRECTIVES)
    for task, m in zip(TASKS, (one, two, three))
}
_CASES = {one.Case: one, two.Case: two, three.Case: three}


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
    return (two.Case if "powder" in stored else one.Case)(**values)
