"""Check exported observations as an outside consumer and against geometry."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from drillbench.studio.core import Runtime
from drillbench.studio.exchange import save_sequence
from drillbench.studio.recording import Recording, pointcloud_ply, unproject, project
from drillbench.studio.camera_check import compare_sequence, first_hit


class Frames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name) / "data"
        cls.engine = Runtime()
        a = cls.engine.open("005", "rig_access", 1)
        p = cls.engine.fork(a, 0, 1, 3, "hold")
        cls.doc = dict(project=p, index=1, compare=0, tick=80)
        save_sequence(cls.engine, cls.doc, cls.root, [0, 8, 31])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_first_hit_accounts_for_near_plane_and_foreground(self):
        vertices = np.array(
            [
                [-10, -10, 5],
                [10, -10, 5],
                [0, 10, 5],
                [-1, -1, 2],
                [1, -1, 2],
                [0, 1, 2],
                [-0.3, -1, -1],
                [-0.2, 0.1, 1],
                [0.2, 0.1, 1],
            ],
            float,
        )
        faces = np.arange(9).reshape(3, 3)
        ids = np.array([25, 91, 92])
        rays = np.array([[0.0, 0.0, 1.0], [0.46, -0.1, 1.0], [5.0, 4.0, 1.0]])
        z, t = first_hit(vertices, faces, ids, rays)
        self.assertEqual(t.tolist(), [92, 25, 0])
        self.assertTrue(0 < z[0] < 1)
        self.assertAlmostEqual(z[1], 5.0)
        self.assertEqual(z[2], 0.0)

    def test_sparse_reader_synchronizes_actions_and_unprojects(self):
        seq = Recording(self.root)
        self.assertEqual(seq.ticks, (0, 8, 31))
        self.assertEqual(len(seq), 3)
        with self.assertRaises(KeyError):
            seq.at(9)
        self.assertEqual(seq[0].state["request"], "reset")
        frame = seq.at(8)
        self.assertEqual(frame.tick, 8)
        self.assertEqual(frame.rgb.shape, (720, 720, 3))
        self.assertEqual(frame.section.shape, (640, 640, 3))
        self.assertEqual(frame.tags.dtype, np.uint8)
        self.assertEqual(frame.depth_mm.dtype, np.float32)
        self.assertTrue(np.array_equal(frame.valid, frame.tags > 0))
        self.assertEqual(frame.state["command"], seq.trace[7]["request"])
        valid = frame.valid
        v, u = np.nonzero(valid)
        uv = np.column_stack([u, v])[::79]
        z = frame.depth_mm[valid][::79]
        xyz = unproject(frame.info, uv, z)
        pix, depth = project(frame.info, xyz)
        np.testing.assert_allclose(uv, pix, atol=1e-8, rtol=0)
        np.testing.assert_allclose(z, depth, atol=1e-8, rtol=0)
        center = unproject(frame.info, [[359.5, 359.5]], np.array([20.0]))
        np.testing.assert_allclose(
            center[0],
            np.array(frame.info["origin_mm"])
            + 20 * np.array(frame.info["rotation"])[2],
        )
        header, payload = pointcloud_ply(frame, 4).split(b"end_header\n", 1)
        n = int(valid[::4, ::4].sum())
        self.assertIn(f"element vertex {n}\n".encode(), header)
        self.assertEqual(len(payload), n * 16)
        self.assertEqual(seq[-1].tick, 31)

    def test_replay_and_independent_primary_rays(self):
        result = compare_sequence(self.engine, Recording(self.root), rays=64)
        self.assertEqual(result["frames"], 3)
        self.assertEqual(result["rays"], 192)
        self.assertEqual(result["label_mismatches"], 0)
        self.assertGreater(result["matched_hits"], 100)
        self.assertLess(result["max_abs_depth_mm"], 0.003)
        self.assertEqual(result["selected_path"], 1)

    def test_path_timing_trace_and_channel_corruption(self):
        path = self.root / "index.json"
        original = path.read_bytes()

        def corrupt(fn):
            doc = json.loads(original)
            fn(doc["frames"][1])
            path.write_text(json.dumps(doc))
            try:
                with self.assertRaises(ValueError):
                    list(Recording(self.root))
            finally:
                path.write_bytes(original)

        corrupt(lambda item: item.update(file="../other.png"))
        corrupt(lambda item: item.update(tick=0))
        corrupt(lambda item: item["info"].update(time=0.1))
        corrupt(lambda item: item["info"].update(rotation=np.zeros((3, 3)).tolist()))
        corrupt(lambda item: item["sha256"].update(tags="f" * 64))
        warning = self.root / "commands.csv"
        text = warning.read_text()
        try:
            warning.write_text(text.replace("drill", "fine", 1))
            with self.assertRaises(ValueError):
                Recording(self.root)
        finally:
            warning.write_text(text)
        tags = self.root / "tags/0008.png"
        saved = tags.read_bytes()
        try:
            img = cv2.imread(str(tags), cv2.IMREAD_UNCHANGED)
            img[200, 200] = 237
            cv2.imwrite(str(tags), img)
            corrupt(
                lambda item: item["sha256"].update(
                    tags=sha256(tags.read_bytes()).hexdigest()
                )
            )
        finally:
            tags.write_bytes(saved)
