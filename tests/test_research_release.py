"""Release checks use tiny synthetic files and require no package download."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from drillbench.studio import fixtures
from release.research import build, check


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.wheels = self.root / "wheelhouse"
        self.wheels.mkdir()
        self.wheel = self.wheels / "demo-1.0-py3-none-manylinux_2_24_aarch64.whl"
        with ZipFile(self.wheel, "w") as z:
            z.writestr(
                "demo-1.0.dist-info/METADATA",
                "Name: Demo\nVersion: 1.0\nLicense-Expression: MIT\n",
            )
            z.writestr("demo-1.0.dist-info/LICENSE", "Example only\n")
        self.lock = f"demo==1.0 --hash=sha256:{check.digest(self.wheel)}\n"

    def test_wheel_gate(self):
        wheels = build.inventory(self.lock, self.wheels, "aarch64")
        self.assertEqual(wheels[0]["notices"], ["demo-1.0.dist-info/LICENSE"])
        self.assertEqual(wheels[0]["license"], "MIT")
        for lock, cpu in (
            (self.lock, "x86_64"),
            (self.lock.replace("1.0", "2.0"), "aarch64"),
            (self.lock + self.lock.replace("demo", "missing"), "aarch64"),
        ):
            with self.assertRaises(ValueError):
                build.inventory(lock, self.wheels, cpu)
        self.wheel.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            build.inventory(self.lock, self.wheels, "aarch64")

    def test_installer_detects_damage_and_path_escape(self):
        receipt = self.root / check.MANIFEST
        rel = self.wheel.relative_to(self.root)
        for name in (rel, "../bad", "/bad", "wheelhouse/./bad", "wheelhouse//bad"):
            line = f"{check.digest(self.wheel)}  {name}\n"
            receipt.write_text(line)
            if name == rel:
                self.assertEqual(check.verify_files(self.root), 1)
            else:
                with self.assertRaises(ValueError):
                    check.verify_files(self.root)
        line = f"{check.digest(self.wheel)}  {rel}\n"
        receipt.write_text(line * 2)
        with self.assertRaises(ValueError):
            check.verify_files(self.root)
        receipt.write_text(line)
        other = self.wheels / "extra.whl"
        other.write_bytes(b"extra")
        with self.assertRaises(ValueError):
            check.verify_files(self.root)
        other.unlink()
        moved = self.wheel.rename(self.root / "original")
        self.wheel.symlink_to(moved)
        with self.assertRaises(ValueError):
            check.verify_files(self.root)
        self.wheel.unlink()
        for content in (None, b"changed"):
            if content:
                self.wheel.write_bytes(content)
            with self.assertRaises(ValueError):
                check.verify_files(self.root)

    def test_reproducible_allowlist(self):
        (self.root / "private-untracked.dat").write_bytes(b"restricted")
        files = {"studio": b"runner", "wheelhouse/test.whl": self.wheel}
        second = dict(reversed(list(files.items())))
        target = self.root / "test.tar.gz"
        build.archive(target, "demo", files)
        build.archive(self.root / "copy", "demo", second)
        self.assertEqual(target.read_bytes(), (self.root / "copy").read_bytes())
        with tarfile.open(target) as t:
            self.assertEqual(
                sorted(t.getnames()),
                ["demo/MANIFEST.sha256", "demo/studio", "demo/wheelhouse/test.whl"],
            )
            self.assertEqual(t.getmember("demo/studio").mode, 0o755)
            t.extractall(self.root, filter="data")
        self.assertEqual(check.verify_files(self.root / "demo"), 2)
        for name in ("../../other", "/tmp/a", "a/../b", "MANIFEST.sha256"):
            with self.assertRaises(ValueError):
                build.archive(self.root / "bad", "demo", {name: b"x"})

    def test_only_pinned_derived_pairs(self):
        blob = b"test"
        pins = {name: hashlib.sha256(blob).hexdigest() for name in fixtures.pair("005")}
        folder = self.root / "assets/v9"
        folder.mkdir(parents=True)
        (folder / "extra.npz").write_bytes(b"other")
        for key in pins:
            (folder / key).write_bytes(blob)
        catalog = {
            "assets/v9/verSe.json": json.dumps(
                {"x/verse005/verse005.nii.gz": "raw digest"}
            ).encode(),
            "assets/v10/verSe.json": b"{}",
            "assets/studio/fixtures.json": json.dumps(pins).encode(),
        }
        found = build.derived(catalog, self.root)
        self.assertEqual(set(found), {"assets/v9/005.npz", "assets/v9/005_outer.npz"})
        (folder / "005.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            build.derived(catalog, self.root)

    def test_missing_offline_inputs_never_download(self):
        with (
            patch.dict(os.environ, DRILLBENCH_OFFLINE="1"),
            patch.object(fixtures, "get") as get,
        ):
            with self.assertRaisesRegex(ValueError, "offline"):
                fixtures.install("005", dest=self.root)
        get.assert_not_called()
