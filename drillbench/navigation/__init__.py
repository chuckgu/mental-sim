"""DrillBench rigid registration experiments. Local simulation only."""

from ..atlas import BASE
from ..atlas import CASES as DEVELOPMENT

HELD_OUT = ("113", "254", "111", "122")
CASES = DEVELOPMENT + HELD_OUT
ROOT = BASE / "runs/v10"
ASSETS = BASE / "assets/v10"
WEB = BASE / "web/v10"
