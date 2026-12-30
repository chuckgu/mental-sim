"""Derive the obscuration rule solely from the 2 x 2 paired development movies."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .occult_area import AreaRule, Bounds, Unresolved, FRAMES, VALID

DEVELOPMENT = (
    Path(__file__).resolve().parents[2] / "benchmarks" / "occult_development.json"
)
FROZEN_SHA256 = "8c10eb1f3ff10c52471bf2af8a10955fbebade942e800826adc16447011e62a3"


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


def _validate(rows):
    if sorted((e.r_out, e.pair_source, e.dry) for e in rows) != list(labels()) or any(
        type(e.dry) is not bool
        or len(e.counts) != FRAMES
        or any(type(n) is not int or not 0 <= n <= VALID for n in e.counts)
        for e in rows
    ):
        raise ValueError(
            "Expected four distinct development pairs with complete movies"
        )


def fit(rows):
    """Replay only the initial, rejected change-of-area experiment."""
    _validate(rows)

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


def _edges(rows):
    _validate(rows)
    dry = max(max(r.counts[-4:]) for r in rows if r.dry)
    vein = min(min(r.counts[-4:]) for r in rows if not r.dry)
    return dry, vein


def limits(rows):
    dry, vein = _edges(rows)
    return Bounds(dry, vein) if dry < vein else Unresolved()


def terminal_study(rows):
    dry, vein = _edges(rows)
    rule = limits(rows)
    rejected = study(rows)
    examples = rejected.pop("examples")
    return dict(
        frames=FRAMES,
        valid_bins=VALID,
        green_below_byte=128,
        final_times_s=[29.7, 29.8, 29.9, 30.0],
        dry_max_fraction=dry / VALID,
        vein_min_fraction=vein / VALID,
        status="separated" if isinstance(rule, Bounds) else "indistinguishable",
        rule=asdict(rule) if isinstance(rule, Bounds) else None,
        rejected_growth=rejected,
        examples=examples,
    )


def reconstruct(obj):
    rows = [Example(**e) for e in obj["examples"]]
    if terminal_study(rows) != obj:
        raise ValueError("Cannot reproduce final area limits from development frames")
    return limits(rows)


def frozen():
    """The benchmark runner never fits a threshold to its own records."""
    if not FROZEN_SHA256 or not DEVELOPMENT.is_file():
        raise ValueError("Development rule must be published before the benchmark")
    raw = DEVELOPMENT.read_bytes()
    if sha256(raw).hexdigest() != FROZEN_SHA256:
        raise ValueError("Changed development record")
    return reconstruct(json.loads(raw))
