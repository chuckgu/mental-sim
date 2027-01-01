"""How far is a lamina from where two X-ray pictures put it, and is it the right one?

The CTs are public ones of 11 people. Every vertebra of the patient has moved a little
since the CT. The pictures are made from that patient. The robot has another CT of the
same person, and a C-arm that stands a little elsewhere than its calibration says.

For each vertebra and draw the robot first asks whether all bone of its CT fits best at
the guess or one vertebra to either side. There it looks for the vertebra twice. Then
the burr touches the lamina in one place or in several, and the robot corrects its plan.
The result says how far the inner face is from where the robot then expects it.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from drillbench.registration.match import Scan, beside, locate, rigid
from drillbench.registration.pictures import exposure, second_scan
from drillbench.registration.views import carm
from drillbench.studio import laminar_window as window

from .laminar_measure import LEVELS, RSP_FROM_RAS, SIDES, key, load_pair

FORMAT = "drillbench.registration/1"
MOVED_DEG, MOVED_MM = (3.0, 1.0, 1.0), 1.0  # of a vertebra since the CT, one sigma
AIMED_DEG, LEANT_DEG = 3.0, 4.0  # of the C-arm, known to the robot
GUESSES = dict(near=3.0, far=8.0)  # degrees and mm, each way
# One sigma of what the calibration misses: source and panel (mm), turn (degrees). Two
# views then miss by 1.6 mm on average, as in a cadaver (Uneri 2014).
SAG = dict(source_mm=2.0, panel_mm=1.3, turn_deg=0.4)
VIEWS = dict(one=(0.0,), two=(0.0, 90.0))  # directions, by the angle from behind
VIEWS |= {f"by{a}": (0.0, float(a)) for a in (15, 30, 45, 60)}
PICTURES = dict(
    plain=dict(),
    # A large patient at a low dose: a quarter of the light, more of it scattered.
    dim=dict(photons=50, scatter=3.0, trunk_mm=(420.0, 320.0)),
)
GROOVE = np.array([[0.0, v] for v in np.linspace(-3.15, 3.15, 7)])  # of the burr's path
TOUCHES = {  # across and along the groove
    1: [[0, 0]],
    5: [[0, 0], [0, -3.15], [0, 3.15], [-2.5, 0], [2.5, 0]],
    9: [[a, b] for a in (-4, 0, 4) for b in (-6, 0, 6)],
}
# What the robot expects of itself, one sigma each: its pose after the pictures, and the
# outline of a bone in its CT where the burr touches it.
SHIFT_MM, TURN_DEG, FELT_MM = 1.0, 0.7, 0.4
EDGE_MM = 1.0  # 95 % of the inner faces are flat within half of this under the groove


class Bone:
    """One vertebra of a CT as a smooth field: 1/2 on its surface."""

    def __init__(self, scan, label):
        box = tuple(
            slice(max(s.start - 8, 0), s.stop + 8) for s in scan.boxes[label - 1]
        )
        mask = (scan.labels[box] == label).astype(np.float32)
        self.field = ndi.gaussian_filter(mask, 0.65 / scan.spacing)
        back = np.linalg.inv(scan.affine)
        self.turn = back[:3, :3]
        self.shift = back[:3, 3] - [s.start for s in box]

    def inside(self, points):
        at = points @ self.turn.T + self.shift
        return ndi.map_coordinates(self.field, at.T, order=1)


class Lamina:
    """Where the tool of the task stands on one lamina. Places in mm of the CT."""

    def __init__(self, scan, label, side, row, planned):
        turn = RSP_FROM_RAS @ scan.affine[:3, :3]
        frame = window.local_frame(scan.labels.astype("u1"), label, turn)
        centre = scan.affine[:3, :3] @ frame.center + scan.affine[:3, 3]
        axes = RSP_FROM_RAS.T @ frame.axes
        tool = axes @ window.axis_frame(side)
        # It stands square to the outer face.
        lean = np.array([*(-np.array(row["nominal"]["outer_slope"])), 1.0])
        out = tool @ (lean / np.linalg.norm(lean))
        along = tool[:, 1] - out * (tool[:, 1] @ out)
        along /= np.linalg.norm(along)
        self.tool = np.stack([np.cross(along, out), along, out], axis=1)
        self.origin = centre + axes @ np.array(row["center_rsp_mm"])
        # Heights count from the outer face that the plan shows midway.
        self.origin = self.origin + out * self.faces(planned, np.zeros((1, 2)))[0][0]

    def faces(self, bone, places, error=np.eye(4), high=14.0, low=-22.0, step=0.1):
        """Heights of the outer and the inner face at places of the plan.

        `error` takes a place of the plan to the place of the CT that the tool meets
        there.
        """
        w = np.arange(high, low, -step)
        p = self.origin + np.atleast_2d(places) @ self.tool[:, :2].T
        q = p[:, None] + w[None, :, None] * self.tool[:, 2]
        q = q @ error[:3, :3].T + error[:3, 3]
        f = bone.inside(q.reshape(-1, 3)).reshape(len(p), -1)
        on, n = f >= 0.5, np.arange(len(p))
        first = on.argmax(1)
        after = (np.arange(len(w)) > first[:, None]) & ~on
        last = after.argmax(1)
        good = on.any(1) & after.any(1) & (first > 0)

        def cross(i):
            a, b = f[n, i - 1], f[n, i]
            return w[i - 1] - step * (a - 0.5) / np.where(a != b, a - b, 1)

        return tuple(
            np.where(good, cross(np.maximum(i, 1)), np.nan) for i in (first, last)
        )


@dataclass(frozen=True)
class Person:
    """One CT is the patient, another of the same person belongs to the robot."""

    code: str
    patient: Scan
    plan: Scan
    real: dict
    drawn: dict
    laminae: dict

    @classmethod
    def load(cls, code, rows):
        labels, affine, ct = load_pair(code)
        source = Scan(np.asarray(ct.dataobj), labels, affine)
        scan = source.even()
        plan = second_scan(scan, int(code))
        both = [v for v in LEVELS if v in scan.vertebrae and v in plan.vertebrae]
        drawn = {v: Bone(plan, v) for v in both}
        measured = {r["site"]: r for r in rows if r["status"] == "measured"}
        laminae = {
            (level, side): Lamina(
                source, level, side, measured[key(code, level, side)], drawn[level]
            )
            for level in both
            for side in SIDES
            if key(code, level, side) in measured
        }
        return cls(code, scan, plan, {v: Bone(scan, v) for v in both}, drawn, laminae)


def felt(lamina, drawn, real, error, places):
    """Correction of the plan after the burr has touched the bone in some places.

    Least squares: the drawn outer face should lie where the burr was stopped, and the
    pose should not move further than it is usually off.
    """

    def move(x):
        return rigid(lamina.origin, TURN_DEG * x[3:], SHIFT_MM * x[:3])

    stopped, x = lamina.faces(real, places, error)[0], np.zeros(6)
    for _ in range(3):
        now = lamina.faces(drawn, places, move(x))[0]
        change = [lamina.faces(drawn, places, move(x + d))[0] for d in np.eye(6) / 2]
        change = 2 * (np.stack(change, axis=1) - now[:, None])
        use = np.isfinite(stopped - now) & np.isfinite(change).all(axis=1)
        a = np.vstack([change[use] / FELT_MM, np.eye(6)])
        b = np.r_[(stopped - now)[use] / FELT_MM, -x]
        x = x + np.linalg.lstsq(a, b, rcond=None)[0]
    return move(x)


def believed(lamina, drawn, real, error, places):
    """How far the inner face is from where the robot expects it after its touches.

    None if the groove runs over an edge of the bone, in the patient or in the plan.
    """
    outer, inner = lamina.faces(drawn, GROOVE, felt(lamina, drawn, real, error, places))
    found = lamina.faces(real, GROOVE, error)[1]
    off = found - inner  # > 0: the inner face is nearer than believed
    half, along = len(GROOVE) // 2, GROOVE[:, 1]
    if not np.isfinite(off).all():
        return None
    lines = [np.polyfit(along, face, 1) for face in (found, inner)]
    for face, line in zip((found, inner), lines):
        if np.abs(face - np.polyval(line, along)).max() > EDGE_MM:
            return None
    real_deg, planned_deg = (float(np.degrees(np.arctan(line[0]))) for line in lines)
    return dict(
        nearer_mm=float(off.max()),
        midway_mm=float(off[half]),
        slope_deg=real_deg - planned_deg,
        planned_deg=planned_deg,
        thickness_mm=float(outer[half] - inner[half]),
    )


def trial(
    person,
    label,
    draw,
    *,
    views="two",
    pictures="plain",
    ct="whole",
    guess="near",
    wrong=0,
):
    """One operation. `wrong`: the guess stands this many vertebrae towards the feet."""
    seed = [int(person.code), label, draw]
    rng = np.random.default_rng(seed)
    scan, plan = person.patient, person.plan
    if ct == "short":
        near = [v for v in plan.vertebrae if abs(v - label) < 2]
        plan = plan.part(near[0], near[-1])
    middle = {v: scan.centre(v) for v in scan.vertebrae}
    poses = {
        v: rigid(c, rng.normal(0, MOVED_DEG), rng.normal(0, MOVED_MM, 3))
        for v, c in middle.items()
    }
    real = [
        carm(
            (poses[label] @ [*middle[label], 1.0])[:3],
            angle + rng.normal(0, AIMED_DEG),
            rng.normal(0, LEANT_DEG),
        )
        for angle in VIEWS[views]
    ]
    seen = [
        exposure(view, scan, poses, [*seed, n], **PICTURES[pictures])
        for n, view in enumerate(real)
    ]
    told = [
        view.moved(
            rng.normal(0, SAG["turn_deg"], 3),
            rng.normal(0, SAG["source_mm"], 3),
            rng.normal(0, SAG["panel_mm"], 3),
        )
        for view in real
    ]

    off = rigid(middle[label], *(GUESSES[guess] * rng.uniform(-1, 1, (2, 3))))
    start = beside(scan, label, off @ poses[label], wrong)
    found = locate(plan, label, told, seen, start, draw)
    right = found.way == -wrong
    error = found.pose @ np.linalg.inv(poses[label])
    back = np.linalg.inv(poses[label]) @ found.pose
    point = [*(middle[label] + [0, -12.0, 0]), 1.0]  # towards the laminae
    there = poses[label] @ point
    turn = Rotation.from_matrix(error[:3, :3]).as_rotvec(degrees=True)
    return dict(
        person=person.code,
        level=label - 19,
        draw=draw,
        wrong=wrong,
        right=right,
        turn_deg=turn.tolist(),
        shift_mm=((error @ there) - there)[:3].tolist(),
        apart_mm=found.apart_mm,
        moved_mm=found.moved_mm,
        wide_deg=found.wide_deg,
        shared=found.shared,
        fits={str(k): v for k, v in found.fits.items()},
        lead=found.lead,
        reasons=found.reasons,
        laminae={
            SIDES[side]: {
                n: believed(lamina, person.drawn[level], person.real[level], back, p)
                for n, p in TOUCHES.items()
            }
            for (level, side), lamina in person.laminae.items()
            if level == label and right
        },
    )


def source(split):
    return Path(f"benchmarks/laminar-{split}.json")


SETTING = "split", "views", "pictures", "ct", "guess"
SPARE_MM = 0.63  # that the rules for a lamina known from its CT keep, see TILT.md


def summary(rows):
    """Counts and errors of one setting. `off` is how far a vertebra with the right
    number is from where the robot believes it, near the laminae."""
    good = [r for r in rows if r["right"]]
    off = np.linalg.norm([r["shift_mm"] for r in good], axis=1)
    turn = np.linalg.norm([r["turn_deg"] for r in good], axis=1)
    told = dict(
        operations=len(rows),
        right=len(good),
        refused=sum(bool(r["reasons"]) for r in rows),
        refused_level=sum("level" in r["reasons"] for r in rows),
        started_wrong=sum(not (r["right"] or r["reasons"]) for r in rows),
        off_mean_mm=off.mean(),
        off_95_mm=np.quantile(off, 0.95),
        off_most_mm=off.max(),
        turn_mean_deg=turn.mean(),
        laminae={},
    )
    for n in TOUCHES:
        tried = [f[str(n)] for r in good for f in r["laminae"].values()]
        faces = [f for f in tried if f]
        near = np.array([f["nearer_mm"] for f in faces])
        slope = np.array([f["slope_deg"] for f in faces])
        told["laminae"][str(n)] = dict(
            count=len(faces),
            edge=len(tried) - len(faces),
            beyond_spare=int((near > SPARE_MM).sum()),
            nearer_95_mm=np.quantile(near, 0.95),
            slope_rms_deg=np.sqrt(np.mean(slope**2)),
        )
    return rounded(told, 3)


def rounded(told, digits):
    return json.loads(json.dumps(told), parse_float=lambda x: round(float(x), digits))


def groups(rows):
    found = {}
    for r in rows:
        found.setdefault(tuple(r[k] for k in SETTING), []).append(r)
    return found


def collect(files):
    """One table from the lines of many runs."""
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    return dict(
        format=FORMAT,
        source="public CTs of VerSe, see CT_LAMINA.md",
        license="CC BY-SA 4.0",
        settings=[dict(zip(SETTING, k), **summary(v)) for k, v in groups(rows).items()],
        operations=rounded(rows, 4),
    )


def save(path, table):
    """One operation per line."""
    head = json.dumps({k: v for k, v in table.items() if k != "operations"}, indent=1)
    lines = ",\n".join(json.dumps(r) for r in table["operations"])
    path.write_text(f'{head[:-2]},\n "operations": [\n{lines}\n]}}\n')


def saved(split):
    return Path(f"benchmarks/registration-{split}.json")


def main():
    cli = ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("action", choices=("development", "evaluation", "collect"))
    cli.add_argument("out", type=Path)
    cli.add_argument("--files", nargs="*", type=Path, help="collect: of these runs")
    cli.add_argument("--people", nargs="*", help="only these CTs")
    cli.add_argument("--levels", nargs="*", type=int, default=[3, 4, 5])
    cli.add_argument("--draws", type=int, default=9)
    cli.add_argument("--views", choices=VIEWS, default="two")
    cli.add_argument("--pictures", choices=PICTURES, default="plain")
    cli.add_argument(
        "--ct", choices=("whole", "short"), default="whole", help="short: 3 vertebrae"
    )
    cli.add_argument("--guess", choices=GUESSES, default="near")
    args = cli.parse_args()
    if args.action == "collect":
        return save(args.out, collect(args.files))
    setting = {k: getattr(args, k) for k in SETTING[1:]}
    with args.out.open("w") as out:
        for scan in json.loads(source(args.action).read_text())["scans"]:
            if args.people and scan["case"] not in args.people:
                continue
            if not any(w["status"] == "measured" for w in scan["windows"]):
                continue
            person = Person.load(scan["case"], scan["windows"])
            for level in args.levels:
                label = level + 19
                if label not in person.plan.vertebrae:
                    continue
                for draw in range(args.draws):
                    wrong = (0, -1, 1)[draw % 3]  # a guess may be off by one vertebra
                    line = trial(person, label, draw, wrong=wrong, **setting)
                    line = dict(line, split=args.action, **setting)
                    out.write(json.dumps(line) + "\n")
                    out.flush()


if __name__ == "__main__":
    main()
