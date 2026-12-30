"""Checks independent of nominal uptake or contact results."""

from unittest import TestCase
from itertools import product


class Matching(TestCase):
    def test_arms_and_grid_refinements_cross_every_tissue(self):
        from scripts.research.suction_window_study import design

        cases = list(design())
        self.assertEqual(len(set(cases)), 48)
        self.assertEqual(len({c.label for c in cases}), 48)
        self.assertEqual(
            {(c.tissue, c.policy, c.n, c.dt_us) for c in cases},
            set(
                product(
                    ("dura", "nerve", "ligament", "muscle"),
                    ("free", "fixed", "closed"),
                    (3, 6),
                    (250, 125),
                )
            ),
        )

    def test_tube_travel_and_valve_times_match_between_grids_and_arms(self):
        from scripts.research.suction_window_study import design, command

        for c in design():
            self.assertEqual(44000 % c.dt_us, 0)
            steps = range(0, 44000, c.dt_us)
            actions = [command(c, i) for i in steps]
            self.assertEqual(sum(a.offset_mm == 0.05 for a in actions) * c.dt_us, 32000)
            self.assertEqual(sum(a.offset_mm == 0.45 for a in actions) * c.dt_us, 12000)
            active = [t for t, a in zip(steps, actions) if a.vacuum_mmhg is not None]
            if c.policy == "closed":
                self.assertEqual(active, [])
            else:
                self.assertEqual(active, list(range(8000, 32000, c.dt_us)))
                self.assertEqual({a.vacuum_mmhg for a in actions}, {-40.0, None})

    def test_reject_missing_member_changed_geometry_and_misregistered_tracer(self):
        from scripts.research.suction_window_study import design, paired

        rows = [
            dict(
                label=c.label,
                geometry="fine" if c.n == 6 else "coarse",
                seed_cells=c.n * 10,
                source="sample",
                pose_hash="same_by_dt" + str(c.dt_us),
                device="cpu",
            )
            for c in design()
        ]
        paired(rows)
        self.assertRaises(ValueError, paired, rows[:-1])
        for k in ("label", "seed_cells", "geometry", "source", "pose_hash", "device"):
            broken = [*rows[:-1], rows[-1] | {k: "other"}]
            self.assertRaises(ValueError, paired, broken)
