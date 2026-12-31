"""Public VerSe protocol and attribution. No external images required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import nibabel as nib
import numpy as np

from drillbench.atlas.fetch import checksum
from drillbench.navigation import DEVELOPMENT, HELD_OUT
from scripts.research import laminar_measure as lm


def phantom():
    # Canonical RAS on disk. The geometry construction uses RSP.
    r, s, p = np.mgrid[-34:35, -35:36, -40:61]
    body = (abs(r) < 22) & (abs(s) < 14) & (p < -3) & (p >= -33)
    roof = (abs(r) < 16) & (s >= -18) & (s < 10) & (p >= 12) & (p <= 20)
    spine = (abs(r) < 4) & (s >= -18) & (s < 10) & (p > 20) & (p <= 40)
    labels = ((body | spine | roof) * 23).astype("u1").transpose(0, 2, 1)[:, ::-1]
    return labels, (labels != 0).astype("i2") * 750


class Pairs(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.book = {}
        self.code = DEVELOPMENT[0]
        for ending, data in zip(("_seg", ""), phantom(), strict=True):
            path = self.root / f"verse{self.code}{ending}.nii.gz"
            nib.save(nib.Nifti1Image(data, np.eye(4)), path)
            self.book[path] = checksum(path)
        self.where = patch.object(lm, "sources", return_value=self.book)
        self.where.start()
        self.addCleanup(self.where.stop)

    def test_must_not_ignore_a_changed_ct_or_label(self):
        for path in self.book:
            old = path.read_bytes()
            path.write_bytes(old + b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                lm.load_pair(self.code)
            path.write_bytes(old)

    def test_wrong_affine_even_if_digest_agrees(self):
        path = next(iter(self.book))
        data = nib.load(path).get_fdata()
        mat = np.eye(4)
        mat[1, 3] = 0.8
        nib.save(nib.Nifti1Image(data, mat), path)
        self.book[path] = checksum(path)
        with self.assertRaisesRegex(ValueError, "affine"):
            lm.load_pair(self.code)

    def test_every_attempt_has_a_disposition_and_derived_surface_hash(self):
        result = lm.measure(self.code, self.root, refine=False)
        self.assertEqual(len(result["windows"]), 6)
        measured = [row for row in result["windows"] if row["status"] == "measured"]
        self.assertEqual(
            [row["site"] for row in measured],
            [f"{self.code}-L4-L", f"{self.code}-L4-R"],
        )
        self.assertEqual(
            sum(x["status"] == "level_absent" for x in result["windows"]), 4
        )
        self.assertNotIn(str(self.root), json.dumps(result, allow_nan=False))
        for row in measured:
            self.assertGreater(row["ct_check"]["inner_delta_hu"], 400)
            self.assertIn("range_mm", row["rectangle"]["nominal"])
            self.assertIsNotNone(row["rectangle"]["half_voxel"]["inward"])
            self.assertLess(row["entry_arch_fraction"], 0.5)
            self.assertGreater(row["entry_lateral_mm"], 0)
            self.assertGreater(row["ct_check"]["outer_delta_hu"], 400)
            self.assertAlmostEqual(
                row["nominal"]["center_mm"], 9 / np.sqrt(16 / 21), delta=0.09
            )
            self.assertIn("patch", row)
            self.assertLessEqual(row["packing_error_mm"], 0.000501)
            self.assertAlmostEqual(
                lm.Envelope.unpack(row["patch"]).at(0.0, 0.0)[0],
                lm.read_sheet(self.root, row).at(0.0, 0.0)[0],
                delta=0.000501,
            )
            sheet = lm.read_sheet(self.root, row)
            self.assertEqual(lm.fingerprint(sheet), row["surface_sha256"])
            with self.assertRaisesRegex(ValueError, "surface"):
                lm.read_sheet(self.root, dict(row, surface_sha256="0" * 64))

    def test_cache_does_not_accept_an_unmeasured_or_unrecognised_site(self):
        for site in ("../outside", f"{self.code}-L2-L", "wrong"):
            with self.assertRaises(ValueError):
                lm.read_sheet(self.root, dict(status="measured", site=site))
        with self.assertRaises(ValueError):
            lm.read_sheet(
                self.root, dict(status="arch_absent", site=f"{self.code}-L4-L")
            )


class Separation(TestCase):
    def test_development_cannot_be_substituted_by_evaluation_or_duplicates(self):
        for cases in (
            HELD_OUT,
            DEVELOPMENT[1:] + HELD_OUT[:1],
            DEVELOPMENT[:1] * 8,
            DEVELOPMENT[:-1],
        ):
            with self.assertRaisesRegex(ValueError, "development"):
                lm.archive("development", [dict(case=c, windows=[]) for c in cases])

    def test_all_rejections_must_remain_in_the_archive(self):
        scans = [
            dict(
                case=c,
                windows=[
                    dict(status="arch_short", site=lm.key(c, lvl, side))
                    for lvl in lm.LEVELS
                    for side in lm.SIDES
                ],
            )
            for c in DEVELOPMENT
        ]
        full = lm.archive("development", scans)
        self.assertEqual(full["summary"]["all"]["measured"], 0)
        self.assertIn("by-sa/4.0", full["source"]["license"])
        scans[0]["windows"].pop()
        with self.assertRaisesRegex(ValueError, "Missing"):
            lm.archive("development", scans)

    def test_source_allowlist(self):
        for c in (DEVELOPMENT[0], HELD_OUT[0]):
            paths = lm.sources(c)
            self.assertEqual(
                {p.name for p in paths}, {f"verse{c}.nii.gz", f"verse{c}_seg.nii.gz"}
            )
            self.assertEqual([len(v) for v in paths.values()], [64, 64])
        with self.assertRaises(ValueError):
            lm.sources("../../outside")
