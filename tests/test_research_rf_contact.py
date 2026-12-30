"""One immutable tissue ledger even when the hydraulic surface moves."""

from types import SimpleNamespace
from unittest import TestCase
import numpy as np

from drillbench.studio.rf_domain import Tip
from drillbench.studio.rf_contact import ContactMap, Projection
from drillbench.studio.current import Chamber
from drillbench.studio.thermometry import Tissue as T


def slab(n=3, cutout=False):
    box = Chamber(1 / n)
    x, y, z = box.xyz
    labels = np.zeros(box.shape, np.int32)
    labels[np.broadcast_to(z < 0, box.shape)] = T.LIGAMENT
    labels[np.broadcast_to(z < -0.6, box.shape)] = T.FAT
    if cutout:
        labels[(abs(x) < 0.6) & (abs(y) < 0.6) & (labels == T.LIGAMENT)] = T.VESSEL
    return SimpleNamespace(box=box, z=z.ravel(), pad=0, labels=labels)


class Contact(TestCase):
    def test_new_boundary_takes_no_tissue_from_vessel_or_fat(self):
        for n in (3, 6):
            g = slab(n, True)
            for depth in (0, 0.44, 0.88):
                patch = ContactMap.at(g, (0, 0, 0.88), Tip("split", depth))
                self.assertEqual(patch.blocked.shape, g.box.shape)
                self.assertEqual(bool(patch.blocked.any()), depth > 0)
                self.assertFalse(np.any(patch.blocked & (g.labels > 0)))
                self.assertFalse(np.any(patch.blocked & patch.tool))
                self.assertTrue(np.all(g.labels.ravel()[patch.owner] == T.LIGAMENT))
                np.testing.assert_array_equal(
                    np.sort(patch.members), np.flatnonzero(patch.blocked)
                )
                self.assertEqual(len(patch.owner), len(patch.members))

    def test_microgrid_round_trip_preserves_source_and_type(self):
        for n in (3, 6):
            g = slab(n, True)
            for d in (0, 0.44, 0.88):
                p = ContactMap.at(g, (0.05, 0.01, 0.88), Tip("split", d))
                wet = (g.labels == 0) & ~p.tool & ~p.blocked
                a = Projection(p, wet, 12 // n)
                geom = a.geometry
                self.assertAlmostEqual(a.pitch_mm, 1 / 12)
                self.assertEqual(a.sample(g.labels).shape, geom.wet.shape)
                active = geom.wet | (geom.labels > 0)
                amount = np.random.default_rng(44).uniform(size=active.shape) * active
                out = a.sum_watts(amount)
                self.assertAlmostEqual(out.sum() / amount.sum(), 1, places=13)
                self.assertFalse(out[(g.labels == 0) & ~wet].any())
                self.assertTrue(np.all(a.sample(wet)[geom.wet]))
                self.assertTrue(
                    np.all(
                        a.sample(g.labels)[geom.labels > 0]
                        == geom.labels[geom.labels > 0]
                    )
                )
                for i in (T.LIGAMENT, T.VESSEL, T.FAT):
                    self.assertAlmostEqual(
                        out[g.labels == i].sum(),
                        amount[geom.labels == i].sum(),
                        delta=1e-8,
                    )
                t = np.random.default_rng(21).normal(size=g.labels.shape)
                self.assertAlmostEqual(
                    (t * out).sum(), (a.sample(t) * amount).sum(), delta=1e-9
                )

    def test_unresolved_gaps_do_not_turn_dry_walls_into_saline(self):
        g = slab()
        p = ContactMap.at(g, (0, 0, 0.88), Tip("coaxial", 0))
        wet = (g.labels == 0) & ~p.tool
        wet[g.box.xyz[0].ravel() > 1.8] = False
        q = Projection(p, wet, 2)
        self.assertFalse(q.geometry.wet[q.grid.axes[0] > 2.0].any())
        with self.assertRaises(ValueError):
            q.sum_watts(np.ones_like(q.geometry.wet, float))
        with self.assertRaises(ValueError):
            Projection(p, np.ones_like(wet), 2)
        with self.assertRaises(ValueError):
            Projection(p, np.zeros_like(wet), 2)

    def test_no_ligament_no_closure(self):
        g = slab()
        g.labels[g.labels != 0] = T.FAT
        ContactMap.at(g, (0, 0, 0.88), Tip("coaxial", 0))
        with self.assertRaises(ValueError):
            ContactMap.at(g, (0, 0, 0.88), Tip("coaxial", 0.88))
