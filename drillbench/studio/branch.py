"""Go back to an earlier moment of a running task, bit for bit.

`Moment(env)` copies everything the task holds: the arrays on the graphics card,
the bone, the arm, the powder, the water and the record so far. `back()` puts the
copies into the same objects, so whatever was compiled for their addresses keeps
working. One action can be tried, taken back, and another one tried from exactly
the same state. A policy under test must never get hold of this.
"""

from collections import deque
from collections.abc import Iterator
from functools import partial
from types import CellType, FunctionType, MethodType, ModuleType
from weakref import ReferenceType

import mujoco as mj
import numpy as np

from ..engine import wp

# Never changed by a task.
_STILL = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    range,
    np.generic,
    np.dtype,
    type,
    ModuleType,
    mj.MjModel,
)


def _is_struct(x):
    """What kernels take as one argument. Its attributes mirror a block in C."""
    return any(c.__name__ == "StructInstance" for c in type(x).__mro__)


def _slots(x):
    """Names of the values that an object keeps outside its dictionary."""
    for c in type(x).__mro__:
        names = c.__dict__.get("__slots__", ())
        for name in (names,) if isinstance(names, str) else names:
            if name in ("__dict__", "__weakref__"):
                continue
            hidden = name.startswith("__") and not name.endswith("__")
            name = f"_{c.__name__.lstrip('_')}{name}" if hidden else name
            if hasattr(x, name):
                yield name


class Moment:
    """The state of `root` and of everything that can be reached from it."""

    def __init__(self, root):
        self._undo = []
        self._kept = {}  # keeps every visited object alive, so an id stays its own
        todo = [root]
        while todo:
            x = todo.pop()
            if isinstance(x, _STILL) or id(x) in self._kept:
                continue
            self._kept[id(x)] = x
            todo += self._save(x)

    def back(self):
        """Return to this moment. It can be used again."""
        for undo in self._undo:
            undo()

    @property
    def bytes(self):
        return sum(
            x.capacity if isinstance(x, wp.array) else x.nbytes
            for x in self._kept.values()
            if isinstance(x, (wp.array, np.ndarray))
        )

    def _save(self, x):
        """Copy what is in `x`, and return what it refers to."""
        put = self._undo.append
        if isinstance(x, wp.array):
            if x.device is not None and x.size:
                put(partial(wp.copy, x, wp.clone(x)))
            return ()
        if isinstance(x, np.ndarray):
            if x.flags.writeable:
                put(partial(np.copyto, x, x.copy()))
            return list(x.flat) if x.dtype == object else ()
        if isinstance(x, mj.MjData):
            put(partial(mj.mj_copyData, x, x.model, x.__copy__()))
            return ()
        if _is_struct(x):
            old = {k: v for k, v in vars(x).items() if k != "_ctype"}
            put(partial(self._rename, x, old))
            return old.values()
        if type(x).__module__.partition(".")[0] in ("warp", "ctypes"):
            return ()  # devices, compiled kernels and recorded graphs
        if isinstance(x, dict):
            old = dict(x)
            put(lambda: (x.clear(), x.update(old)))
            return [*old, *old.values()]
        if isinstance(x, (list, deque)):
            old = list(x)
            put(lambda: (x.clear(), x.extend(old)))
            return old
        if isinstance(x, set):
            old = set(x)
            put(lambda: (x.clear(), x.update(old)))
            return old
        if isinstance(x, (tuple, frozenset)):
            return x
        if isinstance(x, np.random.Generator):
            bits, old = x.bit_generator, x.bit_generator.state
            put(lambda: setattr(bits, "state", old))
            return ()
        if isinstance(x, MethodType):
            return (x.__self__,)
        if isinstance(x, partial):
            return (x.func, x.args, x.keywords)
        if isinstance(x, FunctionType):
            return x.__closure__ or ()
        if isinstance(x, CellType):
            old = x.cell_contents
            put(lambda: setattr(x, "cell_contents", old))
            return (old,)
        if isinstance(x, ReferenceType):
            return (x(),)
        if isinstance(x, Iterator):
            raise TypeError(f"A running {type(x).__name__} cannot be copied")
        old = {k: getattr(x, k) for k in _slots(x)}
        if old:
            put(partial(self._rename, x, old))
        inner = getattr(x, "__dict__", None)
        if not isinstance(inner, dict):
            return old.values()
        names = dict(inner)
        put(lambda: (inner.clear(), inner.update(names)))
        return [*old.values(), *names.values()]

    @staticmethod
    def _rename(x, old):
        """Through `setattr`, which also updates what a kernel is given."""
        for name, value in old.items():
            if getattr(x, name) is not value:
                setattr(x, name, value)
