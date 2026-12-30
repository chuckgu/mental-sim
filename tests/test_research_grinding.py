"""Holdout isolation and physically distinct particulate sources."""

from dataclasses import replace
import csv
from pathlib import Path
import unittest

import numpy as np

from drillbench.studio.cut import Layer, Mechanism

DATA = Path(__file__).resolve().parents[1] / "benchmarks/grinding.csv"


class Literature(unittest.TestCase):
    def test_frozen_ids(self):
        with DATA.open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 9)
        self.assertEqual(
            {int(x["id"]) for x in rows if x["split"] == "check"}, {1, 5, 9}
        )
        self.assertEqual(
            {int(x["id"]) for x in rows if x["split"] == "fit"}, {2, 3, 4, 6, 7, 8}
        )

    def test_fit_never_accepts_a_check_case(self):
        from drillbench.studio.grinding import observations, fit

        rows = observations()
        train = tuple(item for item in rows if item.split == "fit")
        self.assertEqual(fit(train), fit(train[::-1]))
        with self.assertRaises(ValueError):
            fit(rows)
        with self.assertRaises(ValueError):
            fit(train[:-1] + (train[0],))
        for row in [r for r in rows if r.id in {1, 5, 9}]:
            for attack in (
                row,
                replace(row, split="fit"),
                replace(row, split="fit", id=train[0].id),
            ):
                with self.subTest(id=row.id), self.assertRaises(ValueError):
                    fit((attack,) + train[1:])

    def test_work_divided_by_volume_uses_si_work(self):
        from drillbench.studio.grinding import (
            segment_mm2,
            observations,
            observed_energy,
        )

        self.assertAlmostEqual(segment_mm2(2, 2), 2 * np.pi)
        row = observations()[1]
        q = segment_mm2(2, row.depth_mm) * row.feed_mm_min / 60
        force_power = row.ft_n * (
            np.pi * 0.004 * row.rpm / 60 + row.feed_mm_min / 60000
        )
        self.assertAlmostEqual(observed_energy(row) * q, force_power)


class Debris(unittest.TestCase):
    def test_nominal_engagement_and_mechanisms(self):
        from drillbench.studio.fragments import chip_um, regime, plate_failure

        self.assertAlmostEqual(chip_um(2, 60000, 8), 0.25)
        self.assertAlmostEqual(chip_um(7, 20000, 2), 10.5)
        self.assertEqual(chip_um(6, 0, 2), 0)
        for h, mode in [
            (0.5, Mechanism.ABRASION),
            (10, Mechanism.CHIP),
            (125, Mechanism.CHIP),
            (130, Mechanism.MIXED),
            (150, Mechanism.MIXED),
            (151, Mechanism.CRACK),
        ]:
            self.assertEqual(regime(h), mode)
        self.assertTrue(plate_failure(4, 0.1, 1.0, 1.0))
        self.assertFalse(plate_failure(0.05, 0.1, 1.0, 1.0))
        self.assertFalse(plate_failure(4, 1.0, 1.0, 1.0))

    def test_strut_sizes_overload_and_volume_fraction(self):
        from drillbench.studio.fragments import FragmentLaw, chip_um

        params = FragmentLaw()
        h = chip_um(4, 40000, 4)
        cortical = params.spectrum(Layer.CORTEX, h)
        trab = params.spectrum(Layer.TRABECULAR, h)
        self.assertGreater(trab.coarse, cortical.coarse)
        self.assertGreater(trab.share(Mechanism.STRUT), 0)
        self.assertEqual(cortical.share(Mechanism.STRUT), 0)
        self.assertGreater(cortical.share(Mechanism.ABRASION), 0.9)
        self.assertGreater(
            params.spectrum(Layer.CORTEX, h, impact_um=180).coarse, cortical.coarse
        )
        self.assertGreater(replace(params, spacing_mm=1.2).strut_mm, params.strut_mm)
        self.assertGreater(replace(params, thickness_mm=0.35).strut_mm, params.strut_mm)
        for layer in Layer:
            for h in (0.25, 5, 60, 140, 200):
                s = params.spectrum(layer, h)
                self.assertAlmostEqual(sum(x.volume_fraction for x in s.bins), 1.0)
                self.assertTrue(
                    all(x.diameter_mm > 0 and x.volume_fraction > 0 for x in s.bins)
                )
            low = params.spectrum(layer, chip_um(2, 40000, 4)).coarse
            self.assertGreater(params.spectrum(layer, chip_um(7, 40000, 4)).coarse, low)
            self.assertGreater(params.spectrum(layer, chip_um(2, 20000, 4)).coarse, low)

    def test_mechanism_switches_and_geometry_bounds(self):
        from drillbench.studio.fragments import FragmentLaw, plate_failure

        law = FragmentLaw(strut_limit=0, overload_limit=0)
        self.assertEqual(law.spectrum(Layer.TRABECULAR, 2).coarse, 0)
        self.assertEqual(
            law.spectrum(Layer.CORTEX, 2, plate_mm=0.18).share(Mechanism.PLATE), 1
        )
        for value in (-1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                FragmentLaw(strut_limit=value)
        with self.assertRaises(ValueError):
            plate_failure(1, 0, 1, 1)


class PublishedReport(unittest.TestCase):
    def test_published_predictions_and_sensitivity(self):
        import json
        from scripts.research.grinding import report

        published = json.loads(DATA.with_name("grinding-check.json").read_text())
        current = report()
        self.assertEqual(current["metrics"]["check"]["ids"], [1, 5, 9])
        self.assertEqual(current["metrics"]["fit"]["ids"], [2, 3, 4, 6, 7, 8])
        self.assertEqual(len(current["assumed_spectra"]), 16)
        self.assertEqual(len(published["coupons"]), 9)
        for expected, row in zip(published["coupons"], current["coupons"], strict=True):
            self.assertEqual(expected["observed"], row["observed"])
            self.assertEqual(expected["split"], row["split"])
            for key, value in row["predicted"].items():
                self.assertAlmostEqual(expected["predicted"][key], value, places=10)
        largest = current["assumed_spectra"][-1]["values"][1]
        no_tail = current["assumed_spectra"][0]["values"][1]
        for tissue in Layer:
            self.assertGreater(
                largest["coarse_volume_fraction"][tissue.name],
                no_tail["coarse_volume_fraction"][tissue.name],
            )
