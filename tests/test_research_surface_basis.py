"""Aperture load transfer in N/mm on the unstrained tetrahedra."""

from unittest import TestCase
import numpy as np


class Basis(TestCase):
    def test_volume_force_work_and_mass_reduce_without_a_fit(self):
        from scripts.research.surface_basis import condense
        from scripts.research.static_traction import Solid
        from scripts.research.indentation import Elastic
        from scripts.research.tissue_mesh import volume
        from drillbench.studio.tissue_fixture import specimen

        t = specimen("nerve")
        mesh = volume(t)
        frozen = Solid(mesh, Elastic())
        data, modes = condense(t)
        idx = np.array(data["nodes"])
        k = np.array(data["stiff_n_mm"])
        m = np.array(data["mass_kg"])
        self.assertGreater(len(idx), 1)
        self.assertFalse(t.fixed[idx].any())
        np.testing.assert_allclose(modes[3 * idx + 2], np.eye(len(idx)), atol=1e-10)
        np.testing.assert_allclose(modes[np.repeat(mesh.fixed, 3)], 0.0, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(k).min(), 0)
        self.assertGreater(np.linalg.eigvalsh(m).min(), 0)
        tangent = frozen.tangent(frozen.points)
        np.testing.assert_allclose(modes.T @ tangent @ modes, k, rtol=1e-8, atol=1e-12)
        # Virtual work and mass checked for a displacement with local curvature.
        y = np.sin(np.arange(len(idx)) * 0.7)
        q = (modes @ y).reshape((-1, 3))
        v = mesh.density_kg_m3 * np.sum(
            frozen.volume * 1e-9 * np.square(q[mesh.cells]).sum(axis=2).mean(axis=1)
        )
        np.testing.assert_allclose(m @ y @ y, v, rtol=1e-10, atol=1e-18)
        forces = (tangent @ q.ravel()).reshape((-1, 3))
        np.testing.assert_allclose(forces[idx, 2], k @ y, atol=1e-11)
        forces[idx, 2] = 0.0
        np.testing.assert_allclose(forces[~mesh.fixed], 0.0, atol=1e-11)

    def test_upper_triangles_cover_both_diagnostic_samplings(self):
        from scripts.research.surface_basis import candidates
        from drillbench.studio.tissue_fixture import specimen, NAMES
        from drillbench.studio.mouth_patch import above

        for name in NAMES:
            t = specimen(name)
            nodes = candidates(t)
            for i in [1, 2]:
                a = above(t, sectors=64 * i, rings=12 * i, lip=4 * i + 1)
                valid = np.isfinite(a.z.ravel())
                self.assertTrue(np.isin(a.ids[valid], nodes).all())
                self.assertTrue(np.isin(np.flatnonzero(a.weights.sum(0)), nodes).all())
