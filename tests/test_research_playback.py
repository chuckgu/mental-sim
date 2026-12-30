"""A failed replay must leave the project server and the next trial usable."""

import os
import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

from drillbench.studio.playback import Playback
from drillbench.studio.serve import Service

PRESET = "wet-sweep-bleed"
RUN = dict(op="mill", preset=PRESET)
POLL = dict(op="mill-progress", preset=PRESET)


def die(pipe):
    pipe.recv()
    pipe.send(("progress", (PRESET, 7, 201)))
    os._exit(19)


class IsolatedLab(unittest.TestCase):
    def setUp(self):
        self.lab = Playback()
        self.addCleanup(self.lab.close)

    def test_progress_does_not_take_the_lab_lock_or_start_a_worker(self):
        s = SimpleNamespace(
            milling=self.lab,
            milling_lock=Lock(),
            store=None,
            check_inputs=lambda _: None,
        )
        with s.milling_lock:
            self.assertEqual(Service.request(s, POLL), dict(done=0, total=0))
            with self.assertRaises(ValueError):
                Service.request(s, dict(POLL, preset="private"))
        self.assertIsNone(self.lab.proc)

    def test_cold_wet_mill_never_captures_on_the_server_stream(self):
        from tempfile import TemporaryDirectory
        from drillbench.engine import wp

        # A dry cut would pass even on the old, shared CUDA stream. A cold
        # irrigated cut records the pressure and particle graphs.
        with TemporaryDirectory() as folder:
            service = Service(folder)
            try:
                self.assertIsNone(service.milling)
                name = "wet-narrow-none"
                with patch.object(
                    wp,
                    "capture_begin",
                    side_effect=AssertionError("CUDA capture in the Studio server"),
                ) as capture:
                    info = service.request(dict(op="mill", preset=name))
                    capture.assert_not_called()
                self.assertTrue(service.milling.proc.is_alive())
                self.assertNotEqual(service.milling.proc.pid, os.getpid())
                self.assertEqual(len(info["trace"]), 105)
                self.assertEqual(
                    service.request(dict(POLL, preset=name)), dict(done=105, total=105)
                )
            finally:
                service.close()

    def test_process_loss_clears_partial_counts_and_allows_next_trial(self):
        with patch("drillbench.studio.playback._run", die):
            with self.assertRaises(RuntimeError):
                self.lab.request(RUN)
        self.assertIsNone(self.lab.proc)
        self.assertEqual(self.lab.request(POLL), dict(done=0, total=0))
        with self.assertRaises(ValueError):
            self.lab.request(dict(op="mill-frame", preset="locked", tick=0))
        p = self.lab.proc
        self.assertTrue(p.is_alive())
        self.assertNotEqual(p.pid, os.getpid())
        info = self.lab.request(dict(op="mill", preset="locked"))
        self.assertTrue(info["trace"])
        self.assertTrue(
            self.lab.request(dict(op="mill-data", preset="locked")).startswith(b"PK")
        )
        self.assertIs(self.lab.proc, p)
        self.lab.close()
        self.assertFalse(p.is_alive())

    def test_service_discards_the_session_after_compute_error(self):
        service = SimpleNamespace(
            milling=None, milling_lock=Lock(), store=None, check_inputs=lambda _: None
        )
        with patch("drillbench.studio.playback._run", fail):
            with self.assertRaises(RuntimeError):
                Service.request(service, RUN)
        self.assertIsInstance(service.milling, Playback)
        self.assertIsNone(service.milling.proc)
        self.assertEqual(Service.request(service, POLL), dict(done=0, total=0))

    def test_failure_never_returns_an_old_frame(self):
        from concurrent.futures import ThreadPoolExecutor
        from time import monotonic

        with patch("drillbench.studio.playback._run", wait_for_parent):
            with ThreadPoolExecutor(max_workers=1) as pool:
                job = pool.submit(self.lab.request, RUN)
                until = monotonic() + 15
                while not job.done() and monotonic() < until:
                    if self.lab.request(POLL)["done"] == 7:
                        break
                    try:
                        job.result(timeout=0.01)
                    except TimeoutError:
                        pass
                self.assertEqual(self.lab.request(POLL), dict(done=7, total=201))
                self.lab.proc.terminate()
                with self.assertRaises(RuntimeError):
                    job.result(timeout=10)
        self.assertEqual(self.lab.request(POLL), dict(done=0, total=0))


def fail(pipe):
    pipe.recv()
    pipe.send(("progress", (PRESET, 7, 201)))
    pipe.send(("failed", None))


def wait_for_parent(pipe):
    pipe.recv()
    pipe.send(("progress", (PRESET, 7, 201)))
    pipe.poll(20)
