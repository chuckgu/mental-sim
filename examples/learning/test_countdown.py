"""Tests of the time-to-report target with the original 10 Hz decision clock."""

import unittest

import numpy as np

from . import validation
from .test_validation import OTHER, trace


class AmbiguousWait(unittest.TestCase):
    def test_median_when_the_last_five_frames_look_alike(self):
        # A toy predictor sees the same input on five consecutive frames.
        # The best constant L1 prediction in that group is the median.
        teacher = trace(125, 124, OTHER)
        groups = np.arange(len(teacher)) // 5
        left = np.minimum(10.0, np.arange(124, -1, -1) / 10)
        binary = teacher.copy()
        timed = teacher.copy()
        for group in np.unique(groups):
            where = groups == group
            binary[where, 13:] = np.median(teacher[where, 13:], axis=0)
            remaining = np.median(left[where])
            if remaining < 0.5:
                timed[where, 13:] = OTHER[13:]
        old, new = (validation.trial(teacher, row) for row in [binary, timed])
        self.assertTrue(old["missing"])
        self.assertEqual(new["delta_s"], -0.4)
        self.assertTrue(new["match"])
