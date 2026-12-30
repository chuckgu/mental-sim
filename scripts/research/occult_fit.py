"""Derive the obscuration rule solely from the 2 x 2 paired development movies."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .occult_area import AreaRule, FRAMES, VALID

DEVELOPMENT = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "occult_development.json"
)
FROZEN_SHA256 = None


def labels():
    return product((0.09, 0.25), (18.0, 38.0), (False, True))


@dataclass(frozen=True, slots=True)
class Example:
    r_out: float
    pair_source: float
    dry: bool
    counts: tuple[int, ...]

    @property
    def delta(self):
        return self.counts[-1] - self.counts[0]


def fit(rows):
    if sorted((e.r_out, e.pair_source, e.dry) for e in rows) != list(labels()) or any(
        type(e.dry) is not bool
        or len(e.counts) != FRAMES
        or any(type(n) is not int or not 0 <= n <= VALID for n in e.counts)
        for e in rows
    ):
        raise ValueError(
            "Expected four distinct development pairs with complete movies"
        )

    def loss(twice):
        misses = sum(not e.dry and 2 * e.delta <= twice for e in rows)
        false = sum(e.dry and 2 * e.delta > twice for e in rows)
        margin = min(abs(2 * e.delta - twice) for e in rows)
        return misses + false, misses, -margin, twice

    best = min(range(2 * VALID + 1), key=loss)
    return AreaRule(best / (2 * VALID))


def study(examples):
    rule = fit(examples)
    return dict(
        frames=FRAMES,
        valid_bins=VALID,
        green_below_byte=128,
        criterion="(last - first) / valid_bins > threshold",
        threshold=rule.threshold,
        misses=sum(not r.dry and r.delta / VALID <= rule.threshold for r in examples),
        unnecessary_handoffs=sum(
            r.dry and r.delta / VALID > rule.threshold for r in examples
        ),
        examples=[dict(asdict(r), counts=list(r.counts)) for r in examples],
    )


def reproduce(obj):
    rows = [Example(**e) for e in obj["examples"]]
    if study(rows) != obj:
        raise ValueError("Cannot reproduce the spatial rule from the development split")
    return fit(rows)


def frozen():
    """The benchmark runner never fits a threshold to its own records."""
    if not FROZEN_SHA256 or not DEVELOPMENT.is_file():
        raise ValueError("Development rule must be published before the benchmark")
    raw = DEVELOPMENT.read_bytes()
    if sha256(raw).hexdigest() != FROZEN_SHA256:
        raise ValueError("Changed development record")
    return reproduce(json.loads(raw))
