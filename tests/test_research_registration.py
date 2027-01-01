"""Where a vertebra lies, found from X-ray pictures of a spine that is made up here."""

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from drillbench.registration import rays
from drillbench.registration.files import (
    _numbers,
    example,
    find,
    label,
    read_scan,
    read_views,
    text,
)
from drillbench.registration.match import (
    LEAD,
    SAME_MM,
    WIDE_DEG,
    Found,
    Match,
    Scan,
    beside,
    locate,
    rigid,
    wide,
)
from drillbench.registration.phantom import spine
from drillbench.registration.pictures import around, exposure, second_scan, trunk
from drillbench.registration.search import smallest
from drillbench.registration.views import View, carm
from scripts.research import laminotomy_placed as placed
from scripts.research import registration_study as study

GPU = wp.is_cuda_available()
ROOT = Path(__file__).resolve().parents[1]


def apart(pose, real, centre):
    """Distance in mm at the vertebra, and the angle between both poses."""
    off = pose @ np.linalg.inv(real)
    at = (real @ [*centre, 1.0])[:3]
    angle = Rotation.from_matrix(off[:3, :3]).magnitude()
    return np.linalg.norm((off @ [*at, 1.0])[:3] - at), np.degrees(angle)


class Rays(unittest.TestCase):
    def test_a_ray_adds_up_what_it_crosses(self):
        box = np.zeros((40, 40, 40), np.float32)
        box[10:30, 10:30, 10:30] = 2.0
        affine = np.diag([0.5, 0.5, 0.5, 1.0])
        affine[:3, 3] = -0.5 * 19.5
        view = carm(np.zeros(3), 0.0, size=65, pixel_mm=0.4)
        picture = rays.Volume(box, np.linalg.inv(affine)).pictures(view, step_mm=0.1)
        # 20 voxels of 0.5 mm with a value of 2, straight through the middle.
        self.assertAlmostEqual(float(picture.numpy()[0, 32, 32]), 20.0, delta=0.05)
        self.assertEqual(float(picture.numpy()[0, 0, 0]), 0.0)

    def test_a_point_appears_where_the_view_says(self):
        rng = np.random.default_rng(3)
        for angle, tilt in ((0, 0), (90, 10), (37, -15)):
            view = carm(np.zeros(3), angle, tilt, size=129, pixel_mm=1.0)
            at = rng.uniform(-15, 15, 3)
            spot = np.zeros((41, 41, 41), np.float32)
            spot[20, 20, 20] = 1.0
            affine = np.eye(4)
            affine[:3, 3] = at - 20
            picture = rays.Volume(spot, np.linalg.inv(affine)).pictures(
                view, step_mm=0.2
            )
            row, column = np.indices((129, 129))
            weight = picture.numpy()[0] / picture.numpy()[0].sum()
            found = (column * weight).sum(), (row * weight).sum()
            np.testing.assert_allclose(found, view.project(at)[0], atol=0.1)

    def test_a_projection_matrix_describes_the_same_view(self):
        view = carm(np.array([3.0, -2.0, 5.0]), 25.0, 8.0, size=65, pixel_mm=1.5)
        again = View.from_matrix(3.7 * view.matrix, view.columns, view.rows)
        points = np.random.default_rng(1).uniform(-40, 40, (20, 3))
        np.testing.assert_allclose(again.project(points), view.project(points))
        scan = spine(spacing=3.0)
        one, two = (scan.bone(22).pictures(v).numpy() for v in (view, again))
        np.testing.assert_allclose(one, two, atol=1.0e-2)

    def test_many_moves_at_once_equal_one_after_the_other(self):
        scan, view = spine(spacing=3.0), carm(np.zeros(3), 90.0, size=97, pixel_mm=2.5)
        moves = [rigid(np.zeros(3), *t) for t in np.arange(18).reshape(3, 2, 3) / 4]
        bone = scan.bone(21)
        together = bone.pictures(view, moves).numpy()
        for move, picture in zip(moves, together):
            np.testing.assert_array_equal(
                bone.pictures(view, move[None]).numpy()[0], picture
            )


class Search(unittest.TestCase):
    def test_it_finds_the_floor_of_a_narrow_turned_valley(self):
        turn = np.linalg.qr(np.random.default_rng(5).normal(size=(6, 6)))[0]
        floor = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 2.0])
        steep = turn @ np.diag([1, 2, 5, 10, 50, 100]) @ turn.T

        def cost(places):
            off = places - floor
            return np.einsum("ni,ij,nj->n", off, steep, off)

        found, (value, _) = smallest(
            cost, np.zeros(6), 3.0, count=24, rounds=150, seed=0, least=1.0e-5
        )
        np.testing.assert_allclose(found, floor, atol=1.0e-3)
        self.assertLess(value, 1.0e-6)
        again, _ = smallest(
            cost, np.zeros(6), 3.0, count=24, rounds=150, seed=0, least=1.0e-5
        )
        np.testing.assert_array_equal(found, again)


class Scans(unittest.TestCase):
    def test_thick_slices_are_filled_without_steps(self):
        # A plate that is as steep in slices of 3 mm as a lamina is in a CT.
        x, y, z = np.indices((31, 90, 40)).astype(float)
        plate = np.abs(y - 20.2 - 1.73 * x) < 8
        plate[:, :, :4] = plate[:, :, -4:] = False
        thick = Scan(700.0 * plate[::3], plate[::3], np.diag([3.0, 1.0, 1.0, 1.0]))
        even = thick.even()
        np.testing.assert_allclose(even.spacing, 1.0)
        self.assertEqual(even.hu.shape, plate.shape)
        steps = np.repeat(plate[::3], 3, axis=0)[1:-1]  # each from its nearest slice
        missed, stepped = (
            (made != plate)[:, :, 12:28].sum() for made in (even.labels, steps)
        )
        self.assertLess(missed, 0.2 * stepped)
        np.testing.assert_allclose(even.centre(1), thick.centre(1), atol=0.3)
        self.assertIs(even.even(), even)

    def test_the_table_is_not_part_of_the_patient(self):
        scan = spine()
        y = scan.affine[1, 1] * np.arange(scan.hu.shape[1]) + scan.affine[1, 3]
        self.assertTrue((scan.hu[:, abs(y + 62) < 1] == 900).all())
        self.assertFalse(scan.body[:, abs(y + 62) < 1].any())
        self.assertTrue(scan.body[:, abs(y) < 51].all())

    def test_the_trunk_goes_on_where_the_field_of_the_ct_ends(self):
        scan = spine()
        middle, half = trunk(scan)
        np.testing.assert_allclose(half, [170, 54], atol=3.0)
        np.testing.assert_allclose(middle, [0, 0], atol=3.0)
        view = carm(np.zeros(3), 0.0, size=128, pixel_mm=3.0)
        path = around(view, scan)
        row, column = np.indices(path.shape)
        # In front of the middle the CT shows all of it. Beside the field it shows
        # nothing, and the oval is 2 sqrt(1 - (100 / 170)^2) of its half depth there.
        self.assertLess(path[64, 64], 8.0)
        across = view.project([[100.0, 0.0, 0.0]])[0]
        c, r = np.round(across).astype(int)
        self.assertAlmostEqual(path[r, c], 2 * half[1] * 0.809, delta=6.0)

    def test_another_ct_of_the_same_person_has_the_bones_in_the_same_place(self):
        scan = spine()
        other = second_scan(scan, 4)
        self.assertNotEqual(other.hu.shape, scan.hu.shape)
        for label in (21, 22, 23):
            np.testing.assert_allclose(
                other.centre(label), scan.centre(label), atol=0.5
            )


class Files(unittest.TestCase):
    def test_both_numberings_name_the_same_vertebra(self):
        self.assertEqual([label(n) for n in ("C1", "T12", "L1", "l5")], [1, 19, 20, 24])
        for name in ("L0", "T13", "S1", "L", "4", ""):
            with self.assertRaises(ValueError):
                label(name)
        # TotalSegmentator: sacrum 25, S1 26, L5 27, L1 31, T12 32, C1 50, ribs later.
        other = np.array([0, 25, 26, 27, 31, 32, 50, 51, 92])
        np.testing.assert_array_equal(
            _numbers(other, "totalsegmentator"), [0, 0, 0, 24, 20, 19, 1, 0, 0]
        )
        np.testing.assert_array_equal(
            _numbers(np.array([0, 1, 24, 25, 26, 28]), "verse"), [0, 1, 24, 25, 0, 0]
        )

    def test_the_example_is_read_as_it_was_written(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder) / "example"
            example(folder)
            scan = read_scan(folder / "ct.nii.gz", folder / "labels.nii.gz")
            made = spine()
            np.testing.assert_allclose(scan.hu, made.hu)
            np.testing.assert_array_equal(scan.labels, made.labels)
            np.testing.assert_allclose(scan.affine, made.affine, atol=1.0e-4)
            guess, views, pictures = read_views(folder / "carm.json")
            truth = np.array(json.loads((folder / "truth.json").read_text())["pose"])
            # The guess is one vertebra too high and a little off.
            self.assertAlmostEqual(
                apart(guess, truth, scan.centre(22))[0], 33.0, delta=6.0
            )
            for view, picture in zip(views, pictures):
                self.assertEqual(picture.shape, (view.rows, view.columns))
                at = view.project((truth @ [*scan.centre(22), 1.0])[:3])[0]
                np.testing.assert_allclose(at, 383.5, atol=12.0)
            # A matrix may have any scale, and the values may run the other way.
            told = json.loads((folder / "carm.json").read_text())
            for row in told["views"]:
                row["matrix"] = (-2.5 * np.array(row["matrix"])).tolist()
                row["bone"] = "dark"
            (folder / "again.json").write_text(json.dumps(told))
            _, again, turned = read_views(folder / "again.json")
            points = np.random.default_rng(0).uniform(-40, 40, (9, 3))
            for a, b in zip(views, again):
                np.testing.assert_allclose(a.project(points), b.project(points))
            np.testing.assert_array_equal(turned[0], -pictures[0])

    def test_what_cannot_be_found_is_said_before_the_search(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder) / "example"
            example(folder)
            files = [folder / n for n in ("ct.nii.gz", "labels.nii.gz", "carm.json")]
            with self.assertRaisesRegex(ValueError, "needs labels of T12"):
                find(*files, "T12")
            told = json.loads(files[2].read_text())
            told["guess"][0][3] += 400.0
            files[2].write_text(json.dumps(told))
            with self.assertRaisesRegex(ValueError, "L3 lies outside picture 1"):
                find(*files, "L3")


class Places(unittest.TestCase):
    """Small pictures, so that this runs without a GPU as well."""

    def test_the_real_pose_shares_more_edges_than_any_near_one(self):
        scan = spine(spacing=3.0)
        centre = scan.centre(22)
        real = rigid(centre, [4.0, -2.0, 3.0], [2.0, -3.0, 1.0])
        poses = {v: real if v == 22 else np.eye(4) for v in scan.vertebrae}
        views = [carm(centre, a, size=128, pixel_mm=2.4) for a in (0.0, 90.0)]
        seen = [exposure(v, scan, poses, n) for n, v in enumerate(views)]
        match = Match(
            scan.bone(22),
            centre,
            real,
            views,
            seen,
            fine_mm=1.5,
            step_mm=2.0,
            reach_mm=70.0,
        )
        places = np.vstack([np.zeros(6), 4 * np.eye(6), -4 * np.eye(6)])
        self.assertEqual(int(np.argmin(match.cost(places))), 0)
        # In other units, as from another detector, the order stays the same.
        louder = Match(
            scan.bone(22),
            centre,
            real,
            views,
            [500 + 80 * p for p in seen],
            fine_mm=1.5,
            step_mm=2.0,
            reach_mm=70.0,
        )
        np.testing.assert_allclose(louder.cost(places), match.cost(places), rtol=1.0e-3)

    def test_nobody_should_start_when_the_number_or_the_pose_is_open(self):
        def found(fits, apart_mm, wide_deg=90.0):
            way = max(fits, key=fits.get)
            return Found(np.eye(4), fits, way, apart_mm, 0.0, (), wide_deg)

        clear = {-1: 0.2, 0: 0.2 * LEAD + 0.01, 1: 0.1}
        self.assertEqual(found(clear, 0.1).reasons, ())
        self.assertEqual(found(clear, SAME_MM + 0.1).reasons, ("pose",))
        close = {-1: 0.2, 0: 0.2 * LEAD - 0.01, 1: 0.1}
        self.assertEqual(found(close, 0.1).reasons, ("level",))
        self.assertEqual(found(clear, 0.1, WIDE_DEG - 1).reasons, ("depth",))

    def test_two_pictures_from_opposite_sides_are_one(self):
        at = np.array([5.0, 0.0, 10.0])
        views = {a: carm(at, a) for a in (0.0, 40.0, 180.0)}
        for angles, expected in (
            ((0.0,), 0.0),
            ((0.0, 180.0), 0.0),
            ((0.0, 40.0), 40.0),
            ((180.0, 0.0, 40.0), 40.0),
        ):
            found = wide([views[a] for a in angles], at)
            self.assertAlmostEqual(found, expected, delta=0.01)


class Published(unittest.TestCase):
    """The tables of REGISTRATION.md."""

    def test_the_summary_follows_from_the_operations(self):
        for split, people in (("development", 7), ("evaluation", 4)):
            table = json.loads((ROOT / study.saved(split)).read_text())
            rows = table["operations"]
            self.assertEqual(len({r["person"] for r in rows}), people)
            found = study.groups(rows)
            self.assertEqual(len(found), len(table["settings"]))
            for told in table["settings"]:
                mine = found[tuple(told.pop(k) for k in study.SETTING)]
                again = study.summary(mine)
                for name in ("operations", "right", "refused", "started_wrong"):
                    self.assertEqual(again[name], told[name], name)
                self.assertAlmostEqual(again["off_mean_mm"], told["off_mean_mm"], 2)
                # Nobody would have cut the wrong vertebra.
                self.assertEqual(told["started_wrong"], 0)

    def test_both_documents_show_them(self):
        tables = [
            json.loads((ROOT / study.saved(split)).read_text())
            for split in ("development", "evaluation")
        ]
        cells, faces = [], []
        for table in tables:
            found = study.groups(table["operations"])
            for told in table["settings"]:
                mine = found[tuple(told[k] for k in study.SETTING)]
                went = [r for r in mine if not r["reasons"]]
                far = sum(np.linalg.norm(r["shift_mm"]) > 6 for r in went)
                off = [f"{told[f'off_{k}_mm']:.1f}" for k in ("mean", "95", "most")]
                share = f"{told['right']}/{told['operations']}"
                cells.append((share, str(told["refused"]), str(far), *off))
            first = table["settings"][0]
            self.assertEqual((first["views"], first["pictures"]), ("two", "plain"))
            for n, x in first["laminae"].items():
                share = f"{x['beyond_spare']}/{x['count']}"
                ends = f"{x['nearer_95_mm']:.2f}", f"{x['slope_rms_deg']:.1f}"
                faces.append((n, share, *ends))
        for page in ("REGISTRATION.md", "en/REGISTRATION.md"):
            text = (ROOT / "docs/product/research" / page).read_text()
            row = r"\|(\d+/\d+)\|(\d+)\|(\d+)\|([\d.]+)\|([\d.]+)\|([\d.]+)\|$"
            self.assertEqual(sorted(re.findall(row, text, re.M)), sorted(cells))
            row = r"\|(\d)\|(\d+/\d+) \(\d+ %\)\|([\d.]+)\|([\d.]+)\|$"
            self.assertEqual(re.findall(row, text, re.M), faces)

    def test_touching_makes_up_for_a_picture(self):
        """What both pages say of a single one."""
        found = {}
        for split in ("development", "evaluation"):
            table = json.loads((ROOT / study.saved(split)).read_text())
            found |= study.groups(table["operations"])
        plain = "plain", "whole", "near"
        one = [found[s, "one", *plain] for s in ("development", "evaluation")]
        self.assertEqual(sum(r["right"] for rows in one for r in rows), 99)
        self.assertEqual(sum(map(len, one)), 99)
        depth = [np.sqrt(np.mean([r["shift_mm"][1] ** 2 for r in x])) for x in one]
        self.assertEqual([f"{x:.1f}" for x in depth], ["4.1", "3.5"])
        left = [
            study.summary(found["evaluation", views, *plain])["laminae"]["9"]
            for views in ("one", "two")
        ]
        self.assertEqual([f"{x['nearer_95_mm']:.1f}" for x in left], ["1.5", "1.1"])
        for page in ("REGISTRATION.md", "en/REGISTRATION.md"):
            text = (ROOT / "docs/product/research" / page).read_text()
            for x in left:
                self.assertIn(f"({x['beyond_spare']}/{x['count']})", text)

    def test_cutting_with_the_error(self):
        rows = placed.saved("evaluation")
        self.assertEqual(len(rows), 1648)
        self.assertEqual(len({r["site"] for r in rows}), 24)
        self.assertEqual(len({r["site"] for r in placed.saved("development")}), 41)
        self.assertEqual(sum("failed" in r for r in rows), 2)
        for page, english in (("REGISTRATION.md", False), ("en/REGISTRATION.md", True)):
            text = (ROOT / "docs/product/research" / page).read_text()
            self.assertIn(placed.table(rows, english), text)
        found = placed.answers(rows)
        self.assertEqual([x[:2] for x in found], [(66, 6), (18, 6), (18, 3), (6, 2)])
        self.assertLess(found[0][3], 0.001)
        told = [f"{x[3]:.2g}" for x in found[1:]]
        self.assertEqual(told, ["0.0015", "0.0015", "0.29"])


@unittest.skipUnless(GPU, "Minutes without a GPU")
class Whole(unittest.TestCase):
    """Guess to pose on full pictures. Every vertebra has moved on its own."""

    @classmethod
    def setUpClass(cls):
        cls.scan = spine()
        cls.centre = cls.scan.centre(22)

    def pictures(self, scan, seed=0):
        rng = np.random.default_rng(seed)
        poses = {
            v: rigid(scan.centre(v), rng.normal(0, 2, 3), rng.normal(0, 1, 3))
            for v in scan.vertebrae
        }
        views = [carm(self.centre, a, 3.0) for a in (2.0, 88.0)]
        seen = [exposure(v, scan, poses, [seed, n]) for n, v in enumerate(views)]
        return poses[22], views, seen

    def test_the_pose_is_found_even_from_the_neighbour(self):
        real, views, seen = self.pictures(self.scan)
        near = rigid(self.centre, [2.0, -3.0, 2.0], [3.0, 2.0, -3.0]) @ real
        for way in (0, 1):
            guess = beside(self.scan, 22, near, -way)
            found = locate(self.scan, 22, views, seen, guess)
            self.assertEqual((found.way, found.reasons), (way, ()))
            off, turn = apart(found.pose, real, self.centre)
            self.assertLess(off, 0.3)
            self.assertLess(turn, 0.8)

    def test_the_command_finds_the_pose_of_the_example(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder) / "example"
            example(folder)
            files = [folder / n for n in ("ct.nii.gz", "labels.nii.gz", "carm.json")]
            found = find(*files, "L3")
            truth = json.loads((folder / "truth.json").read_text())["pose"]
            off, turn = apart(np.array(found["pose"]), np.array(truth), self.centre)
            self.assertLess(off, 0.3)
            self.assertLess(turn, 0.8)
            self.assertEqual((found["start"], found["towards_feet"]), (True, 1))
            self.assertEqual(json.loads(text(found)), found)

    def test_nobody_can_count_with_three_of_five_equal_vertebrae(self):
        scan = spine(alike=True)
        real, views, seen = self.pictures(scan)
        found = locate(scan.part(21, 23), 22, views, seen, real)
        self.assertIn("level", found.reasons)
        # The CT ends with them in the picture as well, so that all five can be told.
        found = locate(scan, 22, views, seen, real)
        self.assertEqual((found.way, found.reasons), (0, ()))


if __name__ == "__main__":
    unittest.main()
