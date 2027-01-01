"""JSON Lines transport for an outside policy on l4-flavectomy/2.

As in version 1. An answer also says where the lens should be, and an observation where
it is.
"""

from functools import partial

from . import flavectomy_stream as one
from .flavectomy_two import TASK, Command, FlavectomyTwo
from .flavectomy_two_film import pack, still
from .flavectomy_two_rules import RULES, measure
from .flavum_view import camera
from .underside import camera as below

FORMAT = "drillbench.flavectomy-stream/2"
TWO = one.Kit(
    format=FORMAT,
    task=TASK,
    make=FlavectomyTwo,
    command=Command,
    fields=(*one.ONE.fields, "lens"),
    signals=(*one.ONE.signals, "lens"),
    # From below it goes along with the punch from row to row.
    camera=dict(above=camera(), below=below(0.0)),
    rules=RULES,
    measure=measure,
    still=still,
    pack=pack,
)
answer = partial(one.answer, kit=TWO)
session = partial(one.session, kit=TWO)
