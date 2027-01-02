"""Only what lies near a vessel is refined. It must burn the same as the whole box."""

from unittest import TestCase

import numpy as np

from drillbench.skin import Beam, Body, Film, Laser, Resolution, Spray
from drillbench.skin.patch import Layer, Patch, Vessel

LINE = ((-0.60, -0.30), (0.60, 0.50))


def skin():
    layers = Layer("epidermis", 0.06), Layer("dermis", 0.54)
    vessels = (
        Vessel(((-0.62, -0.32, 0.18), (0.62, 0.32, 0.20)), 0.10, 0.02),
        Vessel(((-0.50, 0.45, 0.26), (0.50, 0.45, 0.24)), 0.08, 0.02),
    )
    return Patch((1.4, 1.4), layers, vessels=vessels, pitch_mm=0.02, dz_mm=0.01)


def machine(sparse=True):
    return Laser(
        skin(),
        device="cpu",
        rays=1 << 15,
        resolution=Resolution(sparse=sparse),
        film=Film(),
        body=Body(depth_mm=3),
    )


def course(run, look=lambda run: None):
    """Coolant, light that boils the blood, a pause, and light again."""
    run.spray(Spray(20, 0))
    first = run.fire(Beam(1.2, 16.0), 6.0, section=LINE)
    look(run)
    for pause in (0.004, 0.05):
        run.wait(pause)
        look(run)
    run.fire(Beam(1.2, 6.0), 6.0)
    run.wait(0.2)
    look(run)
    return first


class Sparse(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_, cls.whole = machine(), machine(False)
        cls.states = []
        for run in (cls.run_, cls.whole):
            seen = []
            pulse = course(run, lambda r: seen.append((r.damage(), r.surface_c(15))))
            cls.states.append((seen, pulse.section))

    def test_every_vessel_and_its_thermometers_lie_in_refined_cells(self):
        nest, patch = self.run_.nest, self.run_.patch
        self.assertLess(nest.size, 0.6 * nest.fine.size)
        self.assertEqual(self.whole.nest.size, nest.fine.size)
        live = np.zeros(nest.fine.size, bool)
        live[nest.live.numpy()] = True
        x0, y0, z0 = nest.window[0]
        for z, y, x in np.argwhere(patch.labels > 1):
            if patch.tags[patch.labels[z, y, x]].name in ("blood", "wall"):
                at = np.ravel_multi_index(
                    (z - z0, y - y0, x - x0), nest.fine.mesh.shape
                )
                self.assertTrue(live[at])
        ids, weights = (a.numpy() for a in self.run_.heat.wall.maps[id(nest.fine)])
        self.assertTrue(live[ids[weights > 0]].all())
        # What is never written is still read, times nothing. It has to be a number.
        for grid in (nest.fine.t, nest.fine.next, machine().nest.fine.next):
            np.testing.assert_array_equal(grid.numpy()[~live], 0.0)

    def test_heat_crosses_every_face_once(self):
        for joined in (self.run_.nest, self.whole.nest):
            (a, out), (b, back) = joined.exterior, joined.interior

            def faces(edge):
                rows = np.repeat(
                    np.arange(len(edge.row) - 1), np.diff(edge.row.numpy())
                )
                return rows, edge.col.numpy(), edge.g.numpy()

            (i, j, g), (q, p, h) = faces(out), faces(back)
            self.assertEqual(sorted(zip(i, j, g)), sorted(zip(p, q, h)))
        # No refined cell still exchanges heat with a cell that is not.
        nest = self.run_.nest
        live = np.zeros(nest.fine.size, bool)
        live[nest.live.numpy()] = True
        live = live.reshape(nest.fine.mesh.shape)
        links = nest.interior[0].numpy().reshape(*live.shape, 4)
        for axis in range(3):
            a = np.moveaxis(live, axis, 0)
            g = np.moveaxis(links[..., 2 - axis], axis, 0)[:-1]
            np.testing.assert_array_equal(g[a[:-1] != a[1:]], 0.0)
            self.assertTrue((g[a[:-1] & a[1:]] > 0).all())
        self.assertLess(self.run_.balance()["relative"], 1e-5)

    def test_same_burns_and_walls_as_with_the_whole_box(self):
        (a, film), (b, other) = self.states
        self.assertGreater(a[-1][0]["blood"].fraction_at_boiling.max(), 0.9)
        for (x, warm), (y, heat) in zip(a, b, strict=True):
            for name, most in (("epidermis", 0.02), ("dermis", 0.005), ("wall", 0.005)):
                np.testing.assert_allclose(
                    x[name].fraction_over_one, y[name].fraction_over_one, atol=most
                )
            for field, most in (("peak_c", 1.0), ("temperature_c", 0.5)):
                np.testing.assert_allclose(
                    getattr(x["wall"].samples, field),
                    getattr(y["wall"].samples, field),
                    atol=most,
                )
            np.testing.assert_allclose(x["blood"].vapor_mg, y["blood"].vapor_mg, 0.01)
            # No heat is lost. At the rim of the beam it spreads a little slower.
            self.assertLess(abs((warm - heat).mean()), 0.05)
            self.assertLess((warm - heat).std(), 0.6)
        self.assertLess(np.abs(film.temperature_c - other.temperature_c).mean(), 0.1)

    def test_a_cut_reads_the_grid_that_is_up_to_date(self):
        run = machine()
        run.fire(Beam(1.2, 16.0), 6.0)
        for pause in (0.0, 0.3):  # the finer cells are awake, then asleep
            run.wait(pause)
            self.assertEqual(run._dirty, pause > 0)
            cut, parents = run.cut(LINE), run.heat.temperatures()
            n = run.patch.labels.shape[1]
            x, y = ((cut.xy_mm / run.patch.xy + n / 2).astype(int) // run.factor).T
            z = np.repeat(np.arange(len(run.counts)), run.counts)[:, None]
            near = np.zeros(parents.shape, bool)
            box = zip(run.nest.offset, run.nest.near.shape)
            near[tuple(slice(a, a + m) for a, m in box)] = run.nest.near
            refined = near[z, y, x]
            self.assertTrue(0.05 < refined.mean() < 0.6)
            away = np.abs(cut.temperature_c - parents[z, y, x])
            self.assertLess(away[~refined].max(), 1e-4)
            # The walls have thermometers of their own.
            i, j = (cut.xy_mm / run.patch.xy + n / 2).astype(int).T
            names = np.array([t.name for t in run.patch.tags])
            wall = names[run.patch.labels[:, j, i]] == "wall"
            apart = away[refined & ~wall].max()
            (self.assertLess if pause else self.assertGreater)(apart, 1e-3)

    def test_looking_changes_no_bits(self):
        def last(look):
            run = machine()
            course(run, look)
            return run.nest.fine.state(), run.heat.state(), run.heat.temperatures()

        def look(run):
            run.damage()
            run.surface_c(15)
            run.cut(LINE)

        for a, b in zip(last(lambda run: None), last(look), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_fresh_blood_and_a_new_start(self):
        run = machine()
        run.fire(Beam(1.2, 16.0), 6.0)
        before = run.damage()["wall"].max_omega
        run.refill(np.ones(len(run.patch.segments), bool))
        seen = run.damage()
        np.testing.assert_allclose(seen["blood"].peak_c, 33.0, atol=1e-4)
        np.testing.assert_array_equal(seen["wall"].max_omega, before)
        run.wait(0.1)
        self.assertLess(run.balance()["relative"], 1e-5)
        run.reset()
        self.assertEqual(run.damage()["epidermis"].peak_c.max(), 33.0)
        course(run)
        for name in ("epidermis", "wall"):
            a, b = run.damage()[name], self.states[0][0][-1][0][name]
            np.testing.assert_array_equal(a.max_omega, b.max_omega)
