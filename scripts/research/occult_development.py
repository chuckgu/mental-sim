"""Run the eight development controls. Never call design() or load benchmark rows."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

from drillbench.studio.occult import Scenario
from drillbench.studio.wet import irrigate
from drillbench.studio.wound import Lesion
from .occult_policy import Fixture
from .occult_runs import Arm, simulate, save, read, profile, observe

# Historical clocks for the separate development movies. In particular,
# the second dry 0.25 run was assigned 7 ms independently of the wet one.
OFFSETS = {
    (0.09, 18.0, False): 1,
    (0.25, 18.0, False): 4,
    (0.09, 18.0, True): 1,
    (0.25, 18.0, True): 4,
    (0.09, 38.0, False): 7,
    (0.25, 38.0, False): 1,
    (0.09, 38.0, True): 7,
    (0.25, 38.0, True): 7,
}


def source(p, dry):
    return Lesion(8.3, k=3e-5, vein=False) if dry else Lesion(p)


class Calibration(Scenario):
    __slots__ = ()

    def __post_init__(self):
        if type(self.offset_ms) is not int or not any(
            self.r_out == r
            and self.lesion == source(p, dry)
            and self.offset_ms == clock
            for (r, p, dry), clock in OFFSETS.items()
        ):
            raise ValueError("Only development exposures and clocks are allowed")


@dataclass(frozen=True, slots=True)
class Development(Fixture):
    def scenario(self):
        key = (self.r_out, self.source, self.dry)
        if type(self.dry) is not bool or key not in OFFSETS:
            raise ValueError("Not a development condition")
        return Calibration(self.r_out, source(self.source, self.dry), OFFSETS[key])


def arms():
    for key in OFFSETS:
        yield Arm(Development(*key), "fixed50")


def version():
    # Only the fixed trajectory is executed here. Check every actual action
    # on read. Changes to the downstream classifier do not change this movie.
    v = profile()
    v["files"] = {k: s for k, s in v["files"].items() if k.startswith("drillbench.")}
    v.pop("development")
    v["development_clocks"] = [a.fixture.scenario().offset_ms for a in arms()]
    return v


def frames(item):
    result = item["record"]
    s = result["final"]
    if (
        s["failure"]
        or s["time_s"] != 30
        or not s["cut_complete"]
        or s["cleared_s"] is None
        or s["mode"] != "rgb"
        or result["before"] is None
    ):
        raise ValueError("Missing 7 s post-closure development interval")
    end = result["trace"][230:]
    views = [observe(r, "rgb") for r in end]
    if len(views) != 71 or any(
        o.time_s != (230 + i) / 10 or (i and (o.irrigation or o.valve))
        for i, o in enumerate(views)
    ):
        raise ValueError("Incomplete development movie")
    return views


def main():
    from drillbench.studio.field_view import dark_fraction

    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--only", choices=[a.label for a in arms()])
    args = p.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    v = version()
    tape = None
    for a in arms():
        if args.only and a.label != args.only:
            continue
        if (root / (a.label + ".json")).is_file():
            item = read(root, a, v)
        else:
            print("start", a.label, a.fixture.scenario().offset_ms, flush=True)
            if tape is None:
                tape = irrigate(capture=False)
            item = save(root, v, a, a, simulate(tape, a))
        values = [dark_fraction(o.view) for o in frames(item)]
        print(
            "done",
            a.label,
            *(f"{values[i]:.3f}" for i in (0, 20, 30, 50, 70)),
            f"{values[-1] - values[0]:.3f}",
            round(item["record"]["final"]["wall_s"], 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
