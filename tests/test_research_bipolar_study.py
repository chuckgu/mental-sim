"""The synthetic comparison holds timing, intervention energy and assumptions fixed."""

from collections import Counter, defaultdict
from unittest import TestCase
from drillbench.studio.bipolar import Finish, Observation
from scripts.research.bipolar_study import design, Protocol, Study, analyse, signature


def trace(protocol, colour=(1.0, 1.0, 1.0)):
    policy = Protocol(protocol)
    actions = []
    for i in range(120):
        where = (
            "first"
            if i < 10
            else "moving"
            if i < 17
            else "second"
            if i < 27
            else "moving"
            if i < 35
            else "lift"
        )
        o = Observation(i / 10, (0.0, 0.0, 0.0), where, 50.0, True, None, colour, None)
        a = policy(o)
        if isinstance(a, Finish):
            return actions, a.status
        if a.power_w and where != a.target:
            raise RuntimeError("Non-contact pulse")
        actions.append(a)
    raise RuntimeError("Missing terminal action")


def pulse(a):
    return sum(c.power_w * c.pulse_ms * 0.001 for c in a)


class Plan(TestCase):
    def test_exact_energy_and_path_matched_pairs(self):
        short, status = trace("single")
        split, q = trace("split")
        self.assertEqual((len(short), len(split)), (40, 40))
        self.assertEqual([a.target for a in short], [a.target for a in split])
        self.assertEqual(sum(a.power_w > 0 for a in short), 2)
        self.assertEqual(sum(a.power_w > 0 for a in split), 8)
        self.assertEqual((pulse(short), pulse(split)), (4.0, 4.0))
        self.assertEqual((status, q), ("dry", "dry"))
        for name, energy in (("off", 0.0), ("long", 40.0), ("one", 2.0)):
            self.assertEqual(pulse(trace(name)[0]), energy)
        self.assertRaises(ValueError, Protocol, "guess")

    def test_check_changes_with_observed_colour_and_keeps_ambiguous_reports(self):
        red, s0 = trace("watch", (1.0, 0.7, 0.7))
        white, s1 = trace("watch")
        dim, s2 = trace("watch", (0.75, 0.75, 0.75))
        self.assertEqual((s0, s1, s2), ("bleeding", "dry", "unchecked"))
        self.assertEqual((pulse(red), pulse(white), pulse(dim)), (4.0, 1.0, 1.0))
        for key in ("watch", "off-check", "split-check"):
            steps, _ = trace(key)
            self.assertEqual([x.irrigation for x in steps], [True] * 40 + [False] * 30)

    def test_conditions_and_resolution_pairs_are_predeclared(self):
        cases = list(design())
        self.assertEqual(len(set(cases)), 80)
        self.assertEqual(len({c.label for c in cases}), len(cases))
        self.assertEqual(Counter(c.n for c in cases), {3: 72, 6: 8})
        for c in cases:
            if c.n == 6:
                self.assertIn(c.with_grid(3), cases)
        series = defaultdict(set)
        for c in cases:
            if c.group in ("reference", "controls"):
                continue
            if c.protocol in ("single", "split"):
                series[c.protocol, c.covered, c.share, c.height_cm].add(
                    (c.gap_mm, c.watts)
                )
        for p in ("single", "split"):
            for cover in (True, False):
                for h in (30, 70):
                    for share in (0.2, 0.35, 0.5):
                        self.assertIn((4 / 3, 20), series[p, cover, share, h])
        self.assertEqual(len(signature()), 64)
        self.assertRaises(ValueError, Study, "other", "off")

    def test_timing_score_uses_first_detected_sample_and_retains_no_events(self):
        rows = [
            dict(
                time_s=t, front_mm=q, latent_bleed_ml_min=bleed, epidural_rise_c=t * 0.5
            )
            for t, q, bleed in (
                (0, (0.0, 0.0), 0.98),
                (0.1, (0.1, 0.0), 0.85),
                (0.2, (0.3, 0.0), 0.04),
                (1.0, (0.4, 0.0), 0.02),
            )
        ]
        outcome = analyse(rows)
        self.assertEqual(outcome["first_rim_s"], [0.1, None])
        self.assertEqual(outcome["below_limit_s"], 0.2)
        self.assertEqual(outcome["rise_1s_c"], 0.5)
        self.assertIsNone(analyse(rows[:2])["rise_1s_c"])
        self.assertIsNone(analyse(rows[:2])["below_limit_s"])

    def test_checkpoint_audit_replays_public_observations_and_integrates_actual_commands(
        self,
    ):
        import numpy as np
        from dataclasses import asdict
        from drillbench.studio import bipolar as b
        from scripts.research.bipolar_study import audit, digest

        c = Study("controls", "off", cut=False)
        commands, _ = trace("off")
        view = b.field_view.pack(np.full((36, 36, 3), 255, dtype=np.uint8))
        log = [
            dict(
                time_s=i / 10,
                station="lift" if i >= 35 else "first",
                tip_mm=[0.0, 0.0, 0.0],
                front_mm=[0.0, 0.0],
                latent_bleed_ml_min=0.0,
                height_cm=50.0,
                epidural_rise_c=0.0,
                transmission_rgb=[1.0, 1.0, 1.0],
                view=view,
                action=asdict(a) if a is not None else None,
            )
            for i, a in enumerate([None, *commands])
        ]

        def measure(clock):
            return dict(
                thermal_s=clock,
                heat_error=1.0e-8,
                latent_bleed_ml_min=0.0,
                energy=dict(tissue_j=0.0, saline_j=0.0),
                exposure=False,
                nerve_dose=0.0,
                excess_s=0.0,
                hydraulics=dict(
                    time_s=3.5 + clock,
                    water_error=0.0,
                    volume_error=0.0,
                    network_balance=0.0,
                    blood_error=0.0,
                    supply_error=0.0,
                    blood_ml=0.0,
                ),
            )

        d = measure(4.0)
        d.update(b.score("dry", 0.0, True))
        last = measure(24.0)
        s = dict(
            task=b.TASK,
            engine=b.ENGINE,
            report_s=4.0,
            preparation=dict(time_s=3.5, gaps=0),
            decision=d,
            final=last,
            stop_reason="finish",
            **b.assess(d, last, "finish"),
        )
        r = dict(
            case=asdict(c),
            trace=log,
            trace_digest=digest(log),
            readout=analyse(log),
            summary=s,
        )
        audit(c, r)
        s["nerve_alarm"] = True
        self.assertRaises(ValueError, audit, c, r)
        s["nerve_alarm"] = False
        last["energy"]["saline_j"] = 1.0
        self.assertRaises(ValueError, audit, c, r)
        last["energy"]["saline_j"] = 0.0
        log[2]["action"]["power_w"] = 20
        r["trace_digest"] = digest(log)
        self.assertRaises(ValueError, audit, c, r)
