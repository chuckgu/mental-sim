"""Ranking and material jobs must not inherit active native renderer threads."""

import multiprocessing
import os
from threading import Event, Thread
import unittest
import warnings

from drillbench.studio.workers import worker_map


def worker(i):
    return i, os.getpid(), multiprocessing.get_start_method()


class ProcessStart(unittest.TestCase):
    def test_clean_worker_process_and_deterministic_order(self):
        finished = Event()
        thread = Thread(target=finished.wait)
        thread.start()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", DeprecationWarning)
                with worker_map(2) as apply:
                    rows = list(apply(worker, range(5)))
            self.assertEqual([r[0] for r in rows], list(range(5)))
            self.assertTrue(all(r[1] != os.getpid() and r[2] == "spawn" for r in rows))
        finally:
            finished.set()
            thread.join()

    def test_inline_single_worker(self):
        started = []
        with worker_map(1, initializer=lambda: started.append(True)) as apply:
            self.assertEqual(list(apply(abs, [-1, 0, 1])), [1, 0, 1])
            self.assertEqual(list(apply(worker, [0]))[0][1], os.getpid())
        self.assertEqual(started, [True])
        for invalid in (False, 0, 1.0):
            with self.assertRaises(ValueError), worker_map(invalid):
                pass
