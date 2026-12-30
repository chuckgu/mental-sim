"""Check the actual coupled volume conductor against independent resistors."""

from unittest import TestCase
import numpy as np


def slab(profile=(0.4, 1.5, 0.3, 0.05)):
    sigma = np.broadcast_to([0.0, *profile, 0.0], (4, 3, len(profile) + 2)).copy()
    electrodes = np.zeros(sigma.shape, dtype=np.int8)
    electrodes[:, :, 0] = 1
    electrodes[:, :, -1] = -1
    return sigma, electrodes


class Current(TestCase):
    def test_layers_volts_watts_and_current(self):
        from drillbench.studio.rf_field import Conductor

        for profile in ((0.1, 0.7, 0.25, 0.03), (0.1, 0.1), (1.0,), (1e-5, 1, 1)):
            sigma, poles = slab(profile)
            z = Conductor(sigma > 0, poles, 0.25).solve(sigma)
            series = 1 / (0.25e-3 * np.array(profile))
            resistance = series.sum() / 12
            self.assertAlmostEqual(z.impedance_ohm / resistance, 1, places=9)
            self.assertAlmostEqual(z.voltage(20) ** 2 / resistance, 20)
            self.assertAlmostEqual(z.current(20) ** 2 * resistance, 20)
            expected = (series / series.sum()) * (20 / 12)
            actual = z.watts(20)
            np.testing.assert_allclose(
                actual[:, :, 1:-1],
                np.broadcast_to(expected, (4, 3, len(profile))),
                rtol=1e-7,
            )
            self.assertFalse(actual[poles != 0].any())
            self.assertLess(z.error, 1e-7)
            self.assertAlmostEqual(actual.sum(), 20)
            self.assertFalse(z.watts(0).any())
            for invalid in (-1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    z.watts(invalid)

    def test_saline_parallel_path_does_not_prescribe_tissue_share(self):
        from drillbench.studio.rf_field import Conductor

        sigma, p = slab((1.0,) * 8)
        sigma[2:] *= 1.45
        circuit = Conductor(sigma > 0, p, 1 / 3)
        first = circuit.solve(sigma)
        self.assertAlmostEqual(first.watts(20)[2:].sum(), 20 * 1.45 / 2.45)
        sigma[:2] *= 1e-4
        second = circuit.solve(sigma)
        self.assertAlmostEqual(second.watts(20)[2:].sum(), 20 * 1.45 / (1.45 + 1e-4))
        self.assertGreater(second.impedance_ohm, first.impedance_ohm)
        self.assertLess(second.error, 1e-7)
        # A previous solution is a warm start, not a substitute source.
        sigma[:2] *= 1e4
        np.testing.assert_allclose(
            circuit.solve(sigma).watts(20), first.watts(20), atol=1e-9
        )
        np.testing.assert_allclose(
            circuit.solve(sigma).watts(20),
            Conductor(sigma > 0, -p, 1 / 3).solve(sigma).watts(20),
            atol=1e-9,
        )

    def test_multiple_pole_faces_can_feed_one_control_volume(self):
        from drillbench.studio.rf_field import Conductor

        sigma = np.zeros((3, 3, 3))
        sigma[1, 1, 1] = 1.0
        p = np.zeros_like(sigma, dtype=np.int8)
        p[0, 1, 1] = p[1, 1, 0] = 1
        p[1, 1, 2] = -1
        z = Conductor(sigma > 0, p, 0.25).solve(sigma)
        self.assertAlmostEqual(z.impedance_ohm, 3000.0)
        self.assertAlmostEqual(z.watts(20)[1, 1, 1], 20)

    def test_void_floating_material_and_open_circuit(self):
        from drillbench.studio.rf_field import Conductor

        sigma, p = slab((1, 0, 1, 0, 1))
        with self.assertRaisesRegex(ValueError, "open|Open"):
            Conductor(sigma > 0, p, 0.25)
        sigma[0, 0, 1:-1] = 0.5
        sigma[1, :, 3] = 0
        z = Conductor(sigma > 0, p, 0.25).solve(sigma)
        self.assertFalse(z.watts(20)[2:, :, 3].any())
        self.assertLess(z.error, 1e-7)
        self.assertAlmostEqual(z.watts(20).sum(), 20)

    def test_independent_unstructured_assembly(self):
        from scripts.research.electric import solve
        from drillbench.studio.rf_field import Conductor

        rng = np.random.default_rng(195)
        sigma, p = slab((1,) * 7)
        sigma[:, :, 1:-1] = rng.uniform(0.03, 1.45, size=sigma[:, :, 1:-1].shape)
        sigma[1, 1, 4:-1] = 0
        sigma[2, 0, 2] = 0
        full = Conductor(sigma > 0, p, 1 / 6).solve(sigma)
        s = sigma[:, :, 1:-1]
        a = np.zeros_like(s)
        a[:, :, 0] = 1.0
        b = np.zeros_like(s)
        b[:, :, -1] = s[:, :, -1] > 0
        independent = solve(s, 1 / 6, a, b)
        self.assertAlmostEqual(full.impedance_ohm, 1 / independent.current_a, places=6)
        np.testing.assert_allclose(
            full.watts(1)[:, :, 1:-1],
            independent.heat_w / independent.current_a,
            atol=1e-10,
        )

    def test_invalid_domains_and_stale_topology(self):
        from drillbench.studio.rf_field import Conductor

        s, p = slab()
        for a, b, h in (
            (s, p, 1),
            (s > 0, p[::-1, :1], 1),
            (s >= 0, p, 0.2),
            (s > 0, 2 * p, 0.2),
            (s > 0, p, 0.0),
            (s > 0, p, np.inf),
            (s > 0, p.astype(float), 0.25),
        ):
            with self.assertRaises(ValueError):
                Conductor(a, b, h)
        field = Conductor(s > 0, p, 0.25)
        for x in (s + 0.1, s * 0, -s, s * np.nan, s[:1], s.astype(complex)):
            with self.assertRaises(ValueError):
                field.solve(x)
