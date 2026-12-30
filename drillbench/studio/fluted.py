"""Separate force family for the fluted tool. See FLUTED-PROTOCOL.md."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math

import numpy as np

from ..atlas import BASE

FLUTED = "fluted-size/1"
AREA = "fluted-area/1"
RATIOS = (0.3, 0.5, 1.0, 1.5, 2.5)
EDGES = (4, 8, 12)
MAX_BITE_UM = 0.5
BOUND_UM = 0.001
FILE = BASE / "benchmarks/fluted.json"


@dataclass(frozen=True, slots=True)
class FlutedLaw:
    u_ref: float
    size_exp: float
    normal_ratio: float
    rub_mpa: float = 0.0

    def __post_init__(self):
        if not (
            0 <= self.size_exp <= 1
            and 0.3 <= self.normal_ratio <= 2.5
            and 0 <= self.u_ref < math.inf
            and 0 <= self.rub_mpa < math.inf
            and self.u_ref + self.rub_mpa > 0.0
        ):
            raise ValueError("Invalid fluted coefficients")

    def fields(self, bite_um, surface_m_s):
        h = np.clip(bite_um, BOUND_UM, MAX_BITE_UM)
        u = self.u_ref * (h / 0.25) ** (-self.size_exp)
        k = np.full_like(h, self.normal_ratio, dtype=float)
        rub = np.full_like(h, self.rub_mpa, dtype=float)
        return u, k, rub


@lru_cache(maxsize=15)
def fitted(normal_ratio=1.0, edges=8):
    if normal_ratio not in RATIOS or edges not in EDGES:
        raise ValueError("No fluted assumption for this edge count and load ratio")
    table = json.loads(FILE.read_text(encoding="ascii"))
    (fit,) = [
        c
        for c in table["assumptions"]
        if c["k"] == normal_ratio and c["edges"] == edges
    ]
    law = FlutedLaw(**fit["forms"][FLUTED]["coefficients"])
    if law.normal_ratio != normal_ratio or law.rub_mpa != 0.0:
        raise ValueError("Expected the locked size-effect law")
    return law
