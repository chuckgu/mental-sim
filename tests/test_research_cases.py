"""Use only generated NIfTI pairs, made from distributed, pinned fixtures."""

from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np

from drillbench.atlas.scans import Bone, ZERO, BASIS
from drillbench.studio.cases import case_ids, import_pair, describe
from drillbench.studio.catalog import Catalog
from drillbench.studio.core import Runtime
from drillbench.studio.jobs import schedule, execute
from drillbench.studio.rig import Rig
from drillbench.studio.workspace import copy_workspace


def write_pair(root):
    b = Bone("005")
    affine = np.array(b.meta["fixture_to_ras"])
    affine[:3, 3] -= BASIS @ ZERO

    def save(name, ar):
        im = nib.Nifti1Image(ar, affine)
        im.header.set_xyzt_units("mm")
        im.header["descrip"] = "Not for derivative files"
        f = root / name
        nib.save(im, f)
        return f

    seg = np.where((b.labels >= 22) & (b.labels <= 24), b.labels, 0).astype(np.uint8)
    return save("private-name.nii.gz", b.hu), save("other-name.nii.gz", seg)


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.workspace = cls.root / "lab"
        cls.ct, cls.lab = write_pair(cls.root)
        cls.case = import_pair(cls.workspace, cls.ct, cls.lab)["case"]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_roundtrip_without_identifiers(self):
        code = self.case
        self.assertRegex(code, "^local-[0-9a-f]{16}$")
        self.assertEqual(case_ids(self.workspace), (code,))
        self.assertEqual(case_ids(self.root / "other"), ())
        self.assertEqual(import_pair(self.workspace, self.ct, self.lab)["case"], code)
        info = describe(self.workspace, code)
        self.assertTrue(info["goal_cells"] > 0)
        self.assertNotIn("private-name", str(info))
        self.assertNotIn("Not for derivative", str(info))
        self.assertEqual(len(list(self.workspace.rglob("*.nii*"))), 0)
        self.assertEqual(len(list(self.workspace.rglob("*.npz"))), 2)
        e = Runtime(self.workspace)
        project = e.open(code, "rig_goal")
        self.assertEqual(len(e.trace(project, 0)), 106)
        with self.assertRaises(ValueError):
            Runtime(self.root / "other").validate(project)
        with self.assertRaises(ValueError):
            e.open(code, "fine_stop")
        with self.assertRaises(ValueError):
            e.open("../005", "rig_goal")
        with self.assertRaises(ValueError):
            e.validate(dict(project, asset="a" * 64))

    def test_private_job_and_backup(self):
        path = self.workspace
        store = Catalog(path / "studio.sqlite")
        job = store.submit(
            "local",
            dict(
                cases=[self.case], policies=["rig_goal"], lags=[1], rigs=[Rig().data()]
            ),
        )
        task = store.claim()
        result = execute(Runtime(path), task)
        self.assertEqual(result.get("error"), None)
        self.assertTrue(store.finish(task, result))
        self.assertEqual(schedule(job["spec"])[0]["split"], "local")
        self.assertEqual(store.study(job["id"])["done"], 1)
        backup = self.root / "snapshot"
        copy_workspace(path, backup)
        new = self.root / "copy"
        copy_workspace(backup, new, restore=True)
        self.assertEqual(case_ids(new), (self.case,))
        Runtime(new).validate(result["project"])
        damaged = next(new.rglob("*_outer.npz"))
        damaged.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            Runtime(new).validate(result["project"])
        with self.assertRaises(ValueError):
            store.submit("other", dict(job["spec"], cases=["local-0123456789abcdef"]))

    def test_reject_bad_alignment_and_masks_atomically(self):
        dest = self.root / "reject"
        target = self.root / "bad.nii"
        img = nib.load(self.lab)
        raw = np.asarray(img.dataobj)
        shifted = img.affine.copy()
        shifted[0, 3] += 0.1
        for array, transform in [
            (raw, shifted),
            (raw.astype("f") * 0.01, img.affine),
            ((raw == 22).astype("u1"), img.affine),
            (raw[:2], img.affine),
        ]:
            nib.save(nib.Nifti1Image(array, transform), target)
            with self.assertRaises(ValueError):
                import_pair(dest, self.ct, target)
        with self.assertRaises(ValueError):
            import_pair(dest, self.ct, self.lab, labels=(22, 22, 24))
        self.assertEqual(case_ids(dest), ())
        self.assertFalse(list(dest.rglob("*.npz")))
