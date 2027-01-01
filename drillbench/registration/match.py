"""Find the pose of a vertebra from X-ray pictures, and say which vertebra it is.

Pictures of the CT are made from a place that is believed, compared with the real ones
by the edges that both have, and the place is moved until they share the most. The
measure follows gradient information (Pluim 2000) and its use for the spine.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
import warp as wp

from . import rays
from .search import smallest

SOFT_HU = 40.0  # bone counts from here
LOOSE_HU = 180.0  # bone without a label, such as the sacrum and the ribs
BODY_HU, BLOCK_MM = -300.0, 3.0  # the patient, and the grid on which they are told
REACH_MM = 75.0  # around the middle of the vertebra, on each side
ALL_MM = 110.0  # when all bone is compared
FADE_MM = 15.0  # at the ends of the CT
VOXEL = 0.41  # sigma of the values between two voxels, in voxels
DEPTH_MM = 6.0  # outlines further apart end between the two slices


def _depth(shape, spacing):
    """Distance in mm to the outline of a flat shape, positive inside."""
    if not shape.any():
        return np.full(shape.shape, -DEPTH_MM / 2, np.float32)
    inside = ndi.distance_transform_edt(shape, spacing)
    outside = ndi.distance_transform_edt(~shape, spacing)
    # Both count from the middle of the next pixel. The outline is half a pixel nearer.
    half = np.where(shape, -0.5, 0.5) * np.mean(spacing)
    return np.clip(inside - outside + half, -DEPTH_MM, DEPTH_MM).astype(np.float32)


def rigid(about, turn_deg, shift_mm):
    """Turn about a point, then shift."""
    about = np.asarray(about, float)
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(np.radians(turn_deg)).as_matrix()
    m[:3, 3] = about + np.asarray(shift_mm, float) - m[:3, :3] @ about
    return m


class Scan:
    """A CT with labelled vertebrae. `affine` takes indices to right, front, head."""

    def __init__(self, hu, labels, affine):
        self.hu = np.asarray(hu, np.float32)
        self.labels = np.asarray(labels).astype(np.int32)
        self.affine = np.asarray(affine, float)
        self.boxes = ndi.find_objects(self.labels)

    @cached_property
    def spacing(self):
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    def even(self):
        """The same CT with voxels that are about as thick as they are wide.

        Between two thick slices the outline changes evenly from one to the other (Raya
        and Udupa 1990), not in a step.
        """
        scan = self
        for axis in range(3):
            parts = round(scan.spacing[axis] / scan.spacing.min())
            if parts > 1:
                scan = scan._between(axis, parts)
        return scan

    def _between(self, axis, parts):
        n = self.hu.shape[axis]
        line = np.arange((n - 1) * parts + 1) / parts
        low = np.minimum(line.astype(int), n - 2)
        share = (line - low).reshape([-1 if a == axis else 1 for a in range(3)])

        def between(values):
            one, two = (np.take(values, low + k, axis) for k in (0, 1))
            return one + share * (two - one)

        flat = np.delete(self.spacing, axis)
        labels = np.zeros(
            [len(line) if a == axis else s for a, s in enumerate(self.hu.shape)],
            np.int32,
        )
        most = np.zeros(labels.shape, np.float32)
        for label in self.vertebrae:
            box = tuple(
                slice(max(s.start - 4, 0), s.stop + 4) for s in self.boxes[label - 1]
            )
            deep = np.stack(
                [
                    _depth(m, flat)
                    for m in np.moveaxis(self.labels[box] == label, axis, 0)
                ],
                axis,
            )
            whole = np.full(self.hu.shape, -DEPTH_MM, np.float32)
            whole[box] = deep
            whole = between(whole)
            on = whole > most
            labels[on], most[on] = label, whole[on]
        affine = self.affine.copy()
        affine[:3, axis] /= parts
        return Scan(between(self.hu), labels, affine)

    @property
    def vertebrae(self):
        return [n for n, box in enumerate(self.boxes, 1) if box is not None]

    def centre(self, label):
        box = self.boxes[label - 1]
        inside = np.argwhere(self.labels[box] == label).mean(0)
        inside += [s.start for s in box]
        return self.affine[:3, :3] @ inside + self.affine[:3, 3]

    def part(self, first, last):
        """The slices from the head end of one vertebra to the foot end of another."""
        ends = [self.boxes[n - 1][2] for n in (first, last)]
        low, high = min(s.start for s in ends), max(s.stop for s in ends)
        affine = self.affine.copy()
        affine[:3, 3] += affine[:3, 2] * low
        labels = self.labels[:, :, low:high]
        return Scan(self.hu[:, :, low:high], labels, affine)

    def bone(self, label, smooth_mm=0.0):
        """Bone of one vertebra and a box around it: g/cm3 beyond soft tissue."""
        box = tuple(
            slice(max(s.start - 4, 0), s.stop + 4) for s in self.boxes[label - 1]
        )
        mine = self.labels[box] == label
        bone = np.where(mine, np.clip(self.hu[box] - SOFT_HU, 0, None), 0) / 1000
        if smooth_mm:
            bone = ndi.gaussian_filter(bone, smooth_mm / self.spacing)
        shift = np.eye(4)
        shift[:3, 3] = [-s.start for s in box]
        blur = np.hypot(smooth_mm, VOXEL * self.spacing.mean())
        return rays.Volume(bone, shift @ np.linalg.inv(self.affine), blur)

    @cached_property
    def body(self):
        """Where the patient is. The table of the CT is left out.

        Its thin sheets run along the spine and look the same from every vertebra, so
        that nobody could count with them in the picture.
        """
        every = [max(1, round(BLOCK_MM / s)) for s in self.spacing]
        room = [(0, -n % k) for n, k in zip(self.hu.shape, every)]
        hu = np.pad(self.hu, room, mode="edge")
        blocks = [x for n, k in zip(hu.shape, every) for x in (n // k, k)]
        full = hu.reshape(blocks).mean((1, 3, 5)) > BODY_HU
        cube = np.ones((3, 3, 3), bool)
        # Beyond the field the patient goes on.
        thick = ndi.binary_opening(np.pad(full, 2, mode="edge"), cube)
        parts, n = ndi.label(thick)
        if n == 0:
            return np.ones(self.hu.shape, bool)
        mine = parts == 1 + np.argmax(ndi.sum(thick, parts, np.arange(1, n + 1)))
        mine = mine[2:-2, 2:-2, 2:-2]
        for axis, k in enumerate(every):
            mine = np.repeat(mine, k, axis)
        return mine[tuple(slice(n) for n in self.hu.shape)]

    @cached_property
    def _halved(self):
        """All bone in the CT as one piece, at half its resolution."""
        loose = (self.labels == 0) & ((self.hu < LOOSE_HU) | ~self.body)
        bone = np.where(loose, 0, np.clip(self.hu - SOFT_HU, 0, 1500)) / 1000
        n = [s // 2 for s in bone.shape]
        bone = bone[tuple(slice(2 * s) for s in n)]
        bone = bone.reshape(n[0], 2, n[1], 2, n[2], 2).mean((1, 3, 5))
        # The patient goes on where the CT ends: no edge may be seen there.
        line = np.arange(n[2])
        rest = np.minimum(line, line[::-1]) * 2 * self.spacing[2]
        return bone * np.clip(rest / FADE_MM, 0, 1)

    def skeleton(self, smooth_mm=0.0):
        """All bone in the CT as one piece."""
        bone = self._halved
        if smooth_mm:
            bone = ndi.gaussian_filter(bone, smooth_mm / (2 * self.spacing))
        half = np.diag([0.5, 0.5, 0.5, 1.0])
        half[:3, 3] = -0.25
        # Two voxels are taken together here, and values lie between the pairs.
        blur = np.hypot(2 / 12**0.5, 2 * VOXEL) * self.spacing.mean()
        return rays.Volume(
            bone, half @ np.linalg.inv(self.affine), np.hypot(smooth_mm, blur)
        )


class Match:
    """How well a volume near a believed place explains the pictures."""

    def __init__(
        self,
        volume,
        centre,
        guess,
        views,
        pictures,
        *,
        fine_mm,
        step_mm,
        reach_mm,
        like=None,
    ):
        """`guess` takes the CT to the patient, and `centre` is a point of the CT.

        Pixels are taken together until they are `fine_mm` wide at the patient. The
        pictures get the blur of the volume. A blurred bone looks a little smaller, so
        that a sharp one would seem nearer to the source than it is. Costs of two
        matches can be compared if one is made `like` the other.
        """
        self.volume, self.guess, self.step_mm = volume, np.asarray(guess), step_mm
        self.at = (self.guess @ [*centre, 1.0])[:3]
        self.sides = []
        for view, picture in zip(views, pictures, strict=True):
            zoom = view.scale(self.at)
            every = max(1, round(fine_mm * zoom))
            half = int(reach_mm * zoom / every) * every
            c, r = view.project(self.at)[0]
            c = int(np.clip(c - half, 0, max(view.columns - 8 * every, 0)))
            r = int(np.clip(r - half, 0, max(view.rows - 8 * every, 0)))
            columns = min(2 * half, view.columns - c) // every * every
            rows = min(2 * half, view.rows - r) // every * every
            part = np.asarray(picture, float)[r : r + rows, c : c + columns]
            part = part.reshape(rows // every, every, columns // every, every)
            part = ndi.gaussian_filter(part.mean((1, 3)), volume.blur_mm * zoom / every)
            change = rays.slopes(part)
            size = np.linalg.norm(change, axis=-1)
            self.sides.append(
                dict(
                    view=view.window(c, r, columns, rows, every),
                    real=wp.array(change, wp.vec2, device=rays.device()),
                    least=float(np.median(size)),
                    strong=float(np.quantile(size, 0.95)),
                )
            )
        if like is not None:
            for side, other in zip(self.sides, like.sides):
                side.update({k: other[k] for k in ("least", "weight", "whole")})
            return
        for side in self.sides:  # the pictures may be in any unit
            made = volume.pictures(side["view"], self.guess[None], step_mm).numpy()[0]
            size = np.linalg.norm(rays.slopes(made), axis=-1)
            edge = np.quantile(size[size > 0], 0.9) if (size > 0).any() else 1.0
            side["weight"] = side["strong"] / max(float(edge), 1.0e-6)
            # Of the CT, so that skin and bowel in a picture do not take its weight.
            side["whole"] = max(float(size.sum()) * side["weight"], 1.0e-6)

    def shared(self, moves):
        """Share of the edges of the CT that each picture has, one row for each move."""
        found = []
        for side in self.sides:
            made = self.volume.pictures(side["view"], moves, self.step_mm)
            sums = rays.shared(made, side["real"], side["weight"], side["least"])
            found.append(sums / side["whole"])
        return np.stack(found, axis=1)

    def moves(self, places):
        """Places are three angles in degrees and three shifts in mm from the guess."""
        return np.array([rigid(self.at, p[:3], p[3:]) @ self.guess for p in places])

    def cost(self, places):
        return -self.shared(self.moves(places)).sum(axis=1)

    def held(self, places):
        """The cost for one vertebra whose guess comes from all bone: see `PULL`."""
        far = np.asarray(places) / ([HELD_DEG] * 3 + [HELD_MM] * 3)
        return self.cost(places) * (1 - PULL * (far**2).sum(axis=1))


BOUND = 12.0  # degrees and mm around the guess, for all bone
NEAR = 8.0  # and then around the place of all bone, for one vertebra
# It loses this share of its edges when it stands so far from there, four times as much
# when twice as far. One picture alone hardly tells how near a bone is to the source.
PULL, HELD_DEG, HELD_MM = 0.02, 3.0, 2.0
AGAIN = 3.0  # degrees and mm between the starts of the two searches
LEAD = 1.2  # all bone must fit this much better than one vertebra to the side
SAME_MM = 0.5  # and both searches must end this close to each other
WIDE_DEG = 30.0  # and two pictures must be taken from directions so far apart


@dataclass(frozen=True)
class Found:
    """`pose` takes the CT to the patient.

    `fits` says how well all bone fits at the guess (0) and so many vertebrae further
    towards the feet, and `way` is the best of them. `apart_mm` lies between the ends of
    two searches, `moved_mm` between the vertebra and its place if all bone moved as one
    piece. `shared` has the edges of the CT that each picture has. `wide_deg` is the
    angle between the two pictures that differ most.
    """

    pose: np.ndarray
    fits: dict
    way: int
    apart_mm: float
    moved_mm: float
    shared: tuple
    wide_deg: float

    @property
    def lead(self):
        """How much better the chosen vertebra fits than the next best one."""
        rest = max(v for k, v in self.fits.items() if k != self.way)
        return self.fits[self.way] / rest

    @property
    def reasons(self):
        """Why nobody should cut with this pose. Empty if nothing speaks against it."""
        told = []
        if self.lead < LEAD:
            told.append("level")
        if self.apart_mm > SAME_MM:
            told.append("pose")
        if self.wide_deg < WIDE_DEG:
            told.append("depth")
        return tuple(told)


def beside(scan, label, guess, way):
    """The guess, if the vertebra lay `way` vertebrae further towards the feet.

    Beyond the last one in the CT the spine goes on as it ended.
    """
    known = scan.vertebrae
    end = min(max(label + way, known[0]), known[-1])
    step, over = scan.centre(end) - scan.centre(label), label + way - end
    if over:
        before = end - int(np.sign(over))
        step = step + abs(over) * (scan.centre(end) - scan.centre(before))
    aside = np.eye(4)
    aside[:3, 3] = np.asarray(guess)[:3, :3] @ step
    return aside @ guess


def whole(scan, label, views, pictures, guess, seed=0):
    """How well all bone of the CT fits at the guess and some vertebrae beside it.

    One vertebra alone resembles the next too much to tell them apart, so the CT is
    compared as one piece here. It must show more than the vertebra and its neighbours,
    at best the sacrum. The answer has a value and a pose for each vertebra that was
    tried. Both neighbours of the best one are always among them.
    """
    bone, told, todo, first = scan.skeleton(), {}, [1, -1, 0], None
    while todo:
        way = todo.pop()
        match = Match(
            bone,
            scan.centre(label),
            beside(scan, label, guess, way),
            views,
            pictures,
            fine_mm=1.5,
            step_mm=3.0,
            reach_mm=ALL_MM,
            like=first,
        )
        first = first or match
        _, (value, place) = smallest(
            match.cost,
            np.zeros(6),
            4.0,
            count=48,
            rounds=30,
            seed=seed,
            least=0.1,
            bound=BOUND,
        )
        told[way] = -value, match.moves([place])[0]
        if not todo:
            best = max(told, key=lambda k: told[k][0])
            todo = [w for w in (best + 1, best - 1) if w not in told]
    return told


def fit(scan, label, views, pictures, guess, start, seed=0):
    """Pose of one vertebra near the guess from all bone, and the edges it shares."""

    def match(smooth_mm, fine_mm, step_mm):
        return Match(
            scan.bone(label, smooth_mm),
            scan.centre(label),
            guess,
            views,
            pictures,
            fine_mm=fine_mm,
            step_mm=step_mm,
            reach_mm=REACH_MM,
        )

    settings = dict(seed=seed, bound=NEAR)
    rough = match(1.0, 1.0, 2.0)
    _, (_, place) = smallest(
        rough.held, start, 3.0, count=64, rounds=45, least=0.05, **settings
    )
    fine = match(0.5, 0.5, 1.0)
    place, _ = smallest(fine.held, place, 0.5, count=24, rounds=30, **settings)
    pose = fine.moves([place])[0]
    return pose, tuple(map(float, fine.shared(pose[None])[0]))


def wide(views, point):
    """Angle in degrees between the two pictures that differ most, seen from a point."""
    ways = [(point - v.source) / np.linalg.norm(point - v.source) for v in views]
    least = min((abs(a @ b) for a, b in combinations(ways, 2)), default=1.0)
    return float(np.degrees(np.arccos(min(1.0, least))))


def locate(scan, label, views, pictures, guess, seed=0):
    """Pose of a vertebra from a guess that is off by some degrees and mm, or even by
    one vertebra. Look at `reasons` before anything is cut with it."""
    told = whole(scan, label, views, pictures, guess, seed)
    way = max(told, key=lambda k: told[k][0])
    near = told[way][1]
    off = np.random.default_rng(seed).choice([-1, 1], 6) * AGAIN / 3**0.5
    (pose, shared), (again, _) = (
        fit(scan, label, views, pictures, near, start, seed + n)
        for n, start in enumerate((np.zeros(6), off))
    )

    centre = np.array([*scan.centre(label), 1.0])
    apart, moved = (
        float(np.linalg.norm(((pose - other) @ centre)[:3])) for other in (again, near)
    )
    return Found(
        pose=pose,
        fits={k: v for k, (v, _) in told.items()},
        way=way,
        apart_mm=apart,
        moved_mm=moved,
        shared=shared,
        wide_deg=wide(views, (pose @ centre)[:3]),
    )
