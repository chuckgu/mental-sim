"""Measure liquid cell speeds at the moving bone wall without touching the task."""

from unittest import TestCase
import numpy as np
from drillbench.studio.current import STOCK, FREE, POCKET, TUBE, WALL
from scripts.research.drill_film import adjacent, distribution, film


class NearWall(TestCase):
    def test_include_one_face_adjacent_liquid_cell_once_even_in_a_corner(self):
        kind = np.full((5, 4, 3), WALL)
        kind[1:4, 1:3, 1] = FREE
        kind[1, 1, 1] = kind[2, 2, 1] = STOCK
        kind[1, 2, 1] = POCKET
        kind[3, 2, 1] = TUBE
        mask = adjacent(kind)
        self.assertEqual(mask.sum(), 1)
        self.assertTrue(mask[2, 1, 1])
        self.assertFalse(mask[3, 1, 1])

    def test_not_periodic(self):
        kind = np.zeros((5, 4, 3), int)
        kind[0, :, :] = STOCK
        self.assertFalse(adjacent(kind)[-1, :, :].any())

    def test_flat_plate_scales_by_square_root_of_speed(self):
        h = film(np.array([0.0, 10.0, 100.0, 1000.0]))
        self.assertEqual(h[0], 0.0)
        self.assertAlmostEqual(h[-1] / h[1], 10.0)
        self.assertTrue(13000 < h[-1] < 15000)

    def test_pool_cells_not_already_averaged_timesteps(self):
        d = distribution([np.array([0.0, 4.0, 1.0]), np.array([9.0]), np.array([])])
        self.assertEqual(d["cells"], 4)
        self.assertEqual(d["frames"], 3)
        self.assertEqual(d["empty"], 1)
        self.assertEqual(d["p50_mm_s"], 2.5)
        self.assertAlmostEqual(d["p95_mm_s"], 8.25)
        with self.assertRaises(ValueError):
            distribution([np.array([])])

    def test_sample_uses_the_inlet_component_not_the_carrier_tags(self):
        from types import SimpleNamespace
        from scripts.research.drill_film import near

        kind = np.full((6, 5, 5), WALL)
        kind[1:3, 1, 2] = FREE
        kind[3, 2, 2] = FREE  # only a diagonal neighbour
        kind[2, 1, 1] = kind[3, 2, 1] = STOCK
        tags = kind.copy()
        tags[3, 2, 2] = POCKET
        ports = np.zeros_like(kind)
        ports[0, 1, 2] = 1
        u = np.zeros(kind.shape + (3,))
        u[2, 1, 2, 0] = 20.0
        u[3, 2, 2, 0] = 0.1

        def device(a):
            return SimpleNamespace(numpy=lambda: a)

        f = SimpleNamespace(
            box=SimpleNamespace(xyz=np.indices(kind.shape)),
            kind=device(kind),
            velocity=device(u),
            section=device(ports),
        )
        bath = SimpleNamespace(
            fluid=f,
            last=SimpleNamespace(tip=(2.0, 1.0, 0.0)),
            inlet=SimpleNamespace(kind=device(tags)),
        )
        np.testing.assert_array_equal(near(bath), [20.0])
        tags[3, 2, 2] = FREE
        with self.assertRaises(ValueError):
            near(bath)

    def test_complete_source_requires_connectivity_and_matching_counts(self):
        from scripts.research.drill_series import read_film
        from tests.test_research_drill_series import film_data
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from copy import deepcopy
        import json

        data = film_data()
        with TemporaryDirectory() as folder:
            file = Path(folder) / "film.json"

            def read(d):
                file.write_text(json.dumps(d))
                return read_film(file)

            with self.assertRaises(ValueError):
                read(data)
            data.update(connected_to="inlet", unfiltered=deepcopy(data["pooled"]))
            for r in data["observations"]:
                r["excluded"] = 0
            self.assertEqual(read(data), data)
            data["observations"][0]["excluded"] = 1
            with self.assertRaises(ValueError):
                read(data)
            data["unfiltered"]["spin"]["cells"] += 1
            self.assertEqual(read(data), data)
            data["observations"][0]["excluded"] = -1
            with self.assertRaises(ValueError):
                read(data)
