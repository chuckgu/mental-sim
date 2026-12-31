"""Branch on the observation packet, never on geometry or arrival of a hidden event."""

import unittest
from unittest.mock import patch

import numpy as np


def options():
    return [
        dict(
            marker=b,
            selected="power",
            settings={"power": dict(signal="rise4", threshold=2.0)},
        )
        for b in (False, True)
    ]


def readings():
    from scripts.research.laminotomy_policy import ALONG

    a = np.zeros((500, 7))
    a[:, :2] = np.linspace(-1.5, 1.5, 500).reshape(-1, 1) * ALONG
    a[480:, 6] = 3
    marker = -np.arange(31) / 30
    return a, marker


class Response(unittest.TestCase):
    def test_receives_only_complete_packets_and_corrects_the_same_reading(self):
        from scripts.research.breakthrough_response import triggers

        arm, marker = readings()
        self.assertEqual(triggers(arm[:450], marker[:28], options()), {})
        self.assertEqual(triggers(arm, marker, options()), {"arm": 480})
        self.assertEqual(triggers(arm, -marker, options()), {"arm": 480, "marker": 480})
        with self.assertRaises(ValueError):
            triggers(arm[:-1], marker, options())

    def test_no_hidden_depth_and_no_fallback_feature_when_silent(self):
        from scripts.research.breakthrough_response import triggers

        arm, marker = readings()
        settings = options()
        settings[1]["selected"] = None
        self.assertEqual(triggers(arm, -marker, settings), {"arm": 480})
        with self.assertRaises(ValueError):
            triggers(np.column_stack((arm, np.full(len(arm), 3.0))), marker, settings)

    def test_first_alert_in_one_packet_branches_only_once_for_two_policies(self):
        from scripts.research.breakthrough_response import Forks
        from types import SimpleNamespace

        arm, marker = readings()
        record = dict(arm=arm, marker_mm=-marker, depth_mm=np.full(len(arm), -0.1))
        run = SimpleNamespace(capture=lambda: record, blocks=arm.reshape(-1, 50, 7))
        settings = options()
        settings[1]["settings"]["power"]["signal"] = "fall2"
        arm[492:, 6] = 0
        forks = Forks(settings)
        with patch(
            "scripts.research.breakthrough_response.lift",
            return_value={"peak_mm": 0.13},
        ) as action:
            forks.observe(run)
            forks.observe(run)
        action.assert_called_once_with(run)
        self.assertEqual(forks.results["arm"]["sample"], 480)
        self.assertEqual(forks.results["marker"]["sample"], 492)
        self.assertEqual(forks.results["arm"]["action_s"], 1.0)
        self.assertEqual(forks.results["marker"]["peak_mm"], 0.13)
        forks.check(record)
        forks.results["marker"]["sample"] = 481
        with self.assertRaises(ValueError):
            forks.check(record)

    def test_cannot_go_back_to_a_missed_packet(self):
        from scripts.research.breakthrough_response import Forks
        from types import SimpleNamespace

        arm, marker = readings()
        record = dict(
            arm=np.vstack((arm, arm[-50:])), marker_mm=np.r_[marker, -1.0, -1.0, -1.0]
        )
        run = SimpleNamespace(
            capture=lambda: record, blocks=record["arm"].reshape(-1, 50, 7)
        )
        with self.assertRaises(ValueError):
            Forks(options()).observe(run)

    def test_real_lift_does_not_move_the_reference_arm_or_change_its_sensors(self):
        from scripts.research.breakthrough_response import lift
        from scripts.research.breakthrough_trace import Recording
        from scripts.research.breath_study import Job
        from drillbench.studio.laminotomy import PLAN
        from drillbench.studio.live import Motion

        j = Job("p08.2", 1.1, 3, 5.0)
        a, b = Recording(j), Recording(j)
        cmd = Motion((*PLAN.line_mm[0], PLAN.radius_mm - 0.1), 6.0, PLAN.rpm)
        for _ in range(3):
            a.step(cmd)
            b.step(cmd)
        t = a.system.world.grid.elapsed
        r = lift(a, seconds=0.1)
        self.assertGreater(r["raised_mm"], 0.1)
        self.assertLess(r["peak_mm"], -4.0)
        self.assertIsNone(r["opened_s"])
        self.assertEqual(a.system.world.grid.elapsed, t)
        self.assertEqual(a.opened_mm2, b.opened_mm2)
        np.testing.assert_array_equal(a.step(cmd).arm, b.step(cmd).arm)
        for name, x in a.capture().items():
            np.testing.assert_array_equal(x, b.capture()[name])

    def test_matching_signatures_are_required_to_reuse_interventions(self):
        from scripts.research.breakthrough_response import verified

        arm, marker = readings()
        obs = dict(arm=arm, marker_mm=marker)
        meta = dict(rules_sha256="a", branches={"arm": dict(sample=480, action_s=1.0)})
        verified(meta, obs, options(), "a")
        with self.assertRaises(ValueError):
            verified(meta, obs, options(), "b")
        with self.assertRaises(ValueError):
            verified(dict(meta, branches={}), obs, options(), "a")

    def test_fork_reads_only_observations_while_the_unchanged_path_is_saved(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from scripts.research.breath_study import Job
        from scripts.research.breakthrough_trace import capture, read, Report

        output = dict(
            outcome="opened",
            time_s=0.1,
            first_s=0.08,
            opened_mm2=0.1,
            deepest_mm=-0.05,
            first_dura_s=None,
            first_ligament_s=None,
        )
        marks = []
        job = Job("p05.2")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("scripts.research.breakthrough_trace.Recording") as factory,
            patch("scripts.research.breakthrough_trace.Gate") as controller,
        ):
            rec = factory.return_value
            rec.observe.return_value = SimpleNamespace(time_s=0.0)
            rec.step.return_value = SimpleNamespace(time_s=0.1)
            rec.record.return_value = dict(output, gaps_s=(None, None))
            rec.capture.return_value = dict(
                arm=np.zeros((50, 7)),
                marker_mm=np.zeros(4),
                depth_mm=np.full(50, -0.05),
                peak_mm=np.full(50, -0.05),
            )
            controller.return_value.side_effect = [
                SimpleNamespace(arm="move"),
                Report("opened"),
            ]
            path = Path(tmp) / "arm.npz"

            def stamp(run):
                self.assertIs(run, rec)
                marks.append(run.step.call_count)

            def finish(run, record):
                return dict(stamps=marks, points=len(record["arm"]))

            self.assertEqual(
                capture(job, output, path, observe=stamp, extra=finish), "matched"
            )
            meta, record = read(path, job, output)
            self.assertEqual((meta["stamps"], meta["points"]), ([1], 50))
            np.testing.assert_array_equal(
                record["arm"], rec.capture.return_value["arm"]
            )
            self.assertEqual(
                capture(job, output, path, observe=stamp, extra=finish), "cached"
            )
            self.assertEqual(marks, [1])


class ThinWall(unittest.TestCase):
    def test_use_the_thinnest_original_bone_column_including_fractional_wear(self):
        from types import SimpleNamespace
        from scripts.research.breakthrough_response import remaining

        # First column was never solid. Another still has 0.10 + 0.07 mm.
        g = SimpleNamespace(
            h=1 / 3,
            solid=np.array([[[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]]]),
            wear=np.array([[[0.0, 0.0], [0.7, 0.79], [0.0, 0.0]]]),
        )
        w = SimpleNamespace(grid=g, columns=g.solid.any(axis=2))
        self.assertAlmostEqual(remaining(w), 0.17)
        g.wear[0, 1, 1] = 0.80
        self.assertLess(remaining(w), 0.17)
        g.wear[0, 1] = 1
        self.assertEqual(remaining(w), 0)

    def test_first_thin_substep_is_not_the_later_packet_end(self):
        from scripts.research.breakthrough_response import ThinWall
        from unittest.mock import patch
        from types import SimpleNamespace

        state = ThinWall.__new__(ThinWall)
        state.machine = SimpleNamespace(world=object())
        state.thin_s = None
        cut = SimpleNamespace(time_s=0, removed_mm3=0.003)
        point = SimpleNamespace(tick=SimpleNamespace(sample=SimpleNamespace(cut=cut)))
        with (
            patch("scripts.research.breakthrough_response.Recording._referee"),
            patch(
                "scripts.research.breakthrough_response.remaining",
                side_effect=[0.17, 0.169, 0.001],
            ),
        ):
            cut.time_s = 0.022
            state._referee(point)
            self.assertIsNone(state.thin_s)
            cut.time_s = 0.022125
            state._referee(point)
            cut.time_s = 0.024
            state._referee(point)
        self.assertAlmostEqual(state.thin_s, 0.022125)

    def test_empty_preopening_interval_is_valid_but_delayed_thinning_is_not(self):
        from scripts.research.breakthrough_response import validate_geometry

        for thin in (None, 2.000125):
            with self.assertRaises(ValueError):
                validate_geometry(dict(first_s=2.0, thin_s=thin, first_depth_mm=-0.15))
        validate_geometry(dict(first_s=2.0, thin_s=2.0, first_depth_mm=-0.12))
        validate_geometry(dict(first_s=None, thin_s=2.0, first_depth_mm=None))
