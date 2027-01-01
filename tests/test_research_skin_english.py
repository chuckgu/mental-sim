"""Verify the four English skin guides from published records, without CUDA."""

from functools import cache
import json
from math import exp
from pathlib import Path
import re
from statistics import mean, median
import unittest


ROOT = Path(__file__).resolve().parents[1]
EN = ROOT / "docs/product/research/en"


@cache
def record(name):
    return json.loads((ROOT / "benchmarks" / f"skin-{name}.json").read_text())


def guide(topic):
    return (EN / f"SKIN_{topic}.md").read_text()


def tables(topic, language="en"):
    """Preserve row labels, precision and order. Ignore typographic minus signs."""
    text = guide(topic) if language == "en" else (EN.parent / f"SKIN_{topic}.md").read_text()
    return [
        [
            [field.strip(" `").replace("−", "-") for field in row.strip("|").split("|")]
            for row in block.splitlines()[2:]
        ]
        for block in text.split("\n\n")
        if block.startswith("|")
    ]


def p95(values):
    ordered = sorted(values)
    index = (len(ordered) - 1) * 0.95
    i = int(index)
    return ordered[i] + (ordered[i + 1] - ordered[i]) * (index - i)


class LightTables(unittest.TestCase):
    def test_absorption_at_the_edge(self):
        self.assertEqual(
            tables("LIGHT")[0],
            [
                [
                    f"{r['center_x_mm']} mm, {r['tilt_deg']}°",
                    f"{r['open']['outside_j']:.3f}",
                    f"{r['open']['l1']:.1%}",
                    f"{r['mirror']['l1']:.1%}",
                ]
                for r in record("edges")["cases"]
            ],
        )

    def test_timing_includes_slow_pulses(self):
        def count(times):
            return f"{sum(t <= 2 for t in times)}/{len(times)}"

        def timing(label, run):
            times = run.get("each_s", [run["seconds"]])
            read = run.get("each_including_read_s", [run["including_read_s"]])
            return [
                label,
                str(len(times)),
                f"{mean(times):.3f}",
                f"{p95(times):.3f}" if len(times) > 1 else "—",
                count(times),
                f"{mean(read):.3f}",
                count(read),
            ]

        large = record("benchmark")["large"]
        self.assertEqual(
            tables("LIGHT")[1],
            [
                timing("6 ms, first", large),
                timing("6 ms, second", large["overlap_timings"]),
                *(timing(f"{ms} ms, first", large["contrasts"][ms]) for ms in ("1.5", "20")),
            ],
        )
        rows = record("benchmark")["controls"]["components"]
        stages = ("spray_s", "light_s", "pulse_heat_s", "cooling_s", "readout_s", "total_s")
        self.assertEqual(
            tables("LIGHT")[2],
            [
                [label, *(f"{mean(r[key][stage] for r in rows):.3f}" for stage in stages)]
                for key, label in (("initial", "First"), ("repeat", "Second"))
            ],
        )

    def test_regional_variation_uses_the_whole_patch(self):
        large = record("benchmark")["large"]
        tiles = [x for row in large["epidermis"]["by_region"] for x in row]
        segments = large["vessels"]["by_region"]
        self.assertEqual(
            tables("LIGHT")[3],
            [
                [
                    label,
                    str(len(values)),
                    f"{median(values):.2%}",
                    f"{p95(values):.2%}",
                    f"{max(values):.2%}",
                    str(sum(x > 0.02 for x in values)),
                ]
                for label, values in (("Epidermis, 1 mm²", tiles), ("Vessel, 0.5 mm", segments))
            ],
        )

    def test_wall_grid_at_two_fluences(self):
        def by_mesh(name):
            return {(r["mesh"], r["ms"]): r for r in record("benchmark")[name]["cases"]}

        weak, strong = by_mesh("small"), by_mesh("transition")
        labels = {
            "uniform": "Uniform 10 µm",
            "nested": "10 µm near vessels only",
            "merged": "Coarsened through vessels",
            "task_pitch": "20 µm lateral, 10 µm deep",
            "finer_xy": "12.5 µm lateral, 10 µm deep",
            "coarser_xy": "25 µm lateral, 10 µm deep",
        }
        self.assertEqual({r["wall_valid_sites"] for r in strong.values()}, {320})
        self.assertEqual(
            tables("LIGHT")[4],
            [
                [
                    label,
                    " / ".join(
                        f"{weak[mesh, ms]['regions']['wall']['peak_c']:.2f}" for ms in (1.5, 6)
                    ),
                    " / ".join(str(strong[mesh, ms]["wall_hit_sites"]) for ms in (1.5, 6)),
                ]
                for mesh, label in labels.items()
            ],
        )

    def test_independent_and_paired_images(self):
        fields = (
            "pixel_mm",
            "mean_abs_change",
            "change_independent",
            "change_without_shared_bounds",
            "change_preview",
            "change_broad",
        )
        self.assertEqual(
            tables("LIGHT")[5],
            [[f"{row[k]:.2f}" for k in fields] for row in record("view")["network"]["rgb_mae"]],
        )


# Dierickx et al. report purpura at five onset intervals (including a single pulse).
# The phase and wall tables compare different endpoints to the same observations.
PURPURA = ["3.30", "3.90", "4.80", "5.30", "5.50"]


def interval(values, decimals=2):
    return f"{min(values):.{decimals}f}–{max(values):.{decimals}f}"


def first_vapour(row, boiling_c=100):
    bracket = next(t for t in row["thresholds"] if t["boiling_c"] == boiling_c)
    return (bracket["none_j_cm2"] + bracket["first_j_cm2"]) / 2


def vapour_by_delay(rows):
    singles = [first_vapour(r) for r in rows]
    pairs = [
        [
            (p["none_total_j_cm2"] + p["first_total_j_cm2"]) / 2
            for r in rows
            for p in r["pairs"]
            if p["delay_ms"] == ms
        ]
        for ms in (0.1, 1, 3, 10)
    ]
    return [f"{mean(group):.2f}" for group in (singles, *pairs)]


def site(row):
    label = {"covered": "Covered", "exposed": "Sun-exposed"}[row["group"]]
    return f"{label}, {row['diameter_mm']} mm"


class PhaseTables(unittest.TestCase):
    def test_pulse_end_mass_and_cumulative_damage(self):
        expected = []
        for run in record("phase")["network"]["trials"]:
            onset = run["boiling_c"]
            pulse, _, end = run["samples"]
            self.assertAlmostEqual(pulse["at_s"], 0.056)
            self.assertAlmostEqual(end["at_s"], 1.05)
            affected = f"{end['fraction_reached']:.2%}"
            mass = pulse["blood_vapor_mg"] * 1000
            latent = pulse["budget"]["latent_j"]
            expected.append(
                [
                    f"{onset:g}°C" if onset else "Disabled",
                    f"{end['peak_c']:.1f}",
                    affected if onset else affected + " reached 100°C",
                    f"{mass:.3f}" if mass else "0",
                    f"{latent:.5f}" if latent else "0",
                    f"{end['wall_peak_c']:.1f}",
                    f"{end['wall_damage_fraction']:.4%}",
                    str(end["wall_any_covered"]),
                ]
            )
        self.assertEqual(tables("PHASE")[0], expected)

    def test_vapour_ranges_and_glass_tube_means(self):
        data = record("phase")
        temperatures = (100, 120, 140)
        expected = [
            [
                "Human purpura, 585 nm",
                "3.3 ± 0.6",
                *(interval([first_vapour(r, t) for r in data["dierickx"]]) for t in temperatures),
            ]
        ]
        # Kimel et al. observed oxygen bubbles. The simulations track water vapour.
        for nm, observed in ((585, "8.7"), (595, "11.9"), (600, "9.4")):
            rows = [r for r in data["kimel"] if r["wavelength_nm"] == nm]
            self.assertCountEqual((r["lumen_um"] for r in rows), (100, 200, 337))
            expected.append(
                [
                    f"Oxygen bubbles in glass, {nm} nm",
                    observed,
                    *(f"{mean(first_vapour(r, t) for r in rows):.2f}" for t in temperatures),
                ]
            )
        self.assertEqual(tables("PHASE")[1], expected)

    def test_background_blood_fraction(self):
        data = record("phase")
        all_rows = data["dierickx"] + data["backgrounds"]
        expected = [["Human purpura", *PURPURA]]
        for fraction in sorted({r["dermal_blood"] for r in all_rows}):
            rows = [r for r in all_rows if r["dermal_blood"] == fraction]
            self.assertCountEqual((r["lumen_um"] for r in rows), (24, 29, 39, 58))
            expected.append([f"{100 * fraction:g}% dermal blood", *vapour_by_delay(rows)])
        self.assertEqual(tables("PHASE")[2], expected)

    def test_brightest_exposure_and_repeats_at_that_exposure(self):
        data = record("whitening")
        expected = []
        for row in data["groups"]:
            peak = max(row["scan"]["trials"], key=lambda t: t["change"])
            fluence = peak["fluence_j_cm2"]
            self.assertLess(peak["change"], data["threshold_delta_lstar"])
            repeats = [
                r["change"]
                for run in row["check"]
                for r in run["trials"]
                if r["fluence_j_cm2"] == fluence
            ]
            self.assertEqual(len(repeats), 3)
            observed = {"covered": "41 (31–50)", "exposed": "21 (12–31)"}[row["group"]]
            expected.append(
                [site(row), observed, f"{fluence:g}", f"{peak['change']:.2f}", interval(repeats)]
            )
        self.assertEqual(tables("PHASE")[3], expected)

    def test_only_the_voids_change(self):
        populations = [(None, 0), (0.5, 0.01), (0.25, 0.01), (1, 0.01), (0.5, 0.002), (0.5, 0.05)]
        expected = []
        for row in record("whitening")["groups"]:
            cases = {
                (r["radius_um"], r["void_fraction"]): r["trials"][0] for r in row["sensitivity"]
            }
            self.assertEqual(set(cases), set(populations))
            for key in ("vapor_mg", "boiled_mm3", "fluence_j_cm2"):
                self.assertEqual(len({t[key] for t in cases.values()}), 1)
            expected.append([site(row), *(f"{cases[p]['change']:.2f}" for p in populations)])
        self.assertEqual(tables("PHASE")[4], expected)


class ClosureTables(unittest.TestCase):
    def test_living_vessels_keep_both_surroundings(self):
        expected = []
        for r in record("closure")["hamster"]:
            tissue = r["dermal_heat"]
            measured = r["observed"]
            boiling = tissue["boiling"]
            expected.append(
                [
                    f"{r['kind'].capitalize()} {r['lumen_um']}",
                    f"{measured:.1f}",
                    f"{boiling['threshold']:.2f}",
                    f"{boiling['threshold'] / measured - 1:+.0%}",
                    str(boiling["at_ed50"]["directions"]),
                    f"{tissue['linear']['threshold']:.2f}",
                    f"{r['fat_heat']['boiling']['threshold']:.2f}",
                ]
            )
        self.assertEqual(tables("CLOSURE")[0], expected)

    def test_six_flow_proxies_in_both_languages(self):
        data = record("flow")
        labels = (
            ("벽 1방향", "1 wall site"),
            ("벽 8방향", "8 wall sites"),
            ("벽 12방향", "12 wall sites"),
            ("벽 16방향", "16 wall sites"),
            ("혈액 첫 100°C", "First lumen cell at 100°C"),
            ("혈액 부피 50%에서 끓음", "Boiling in 50% of lumen volume"),
        )
        for column, language in enumerate(("ko", "en")):
            with self.subTest(language=language):
                expected = []
                for name, lab in zip(data["endpoints"], labels, strict=True):
                    errors = data["log_ratios"]["90"][name]
                    row = [lab[column]]
                    for study in ("li", "aung", "vargas"):
                        e = errors[study]
                        row.append(f"{exp(e['mean']):.2f} ×/÷ {exp(e['sd']):.2f}")
                    expected.append(row)
                self.assertEqual(tables("CLOSURE", language)[1], expected)

    def test_glass_cell_uses_each_spot_diameter(self):
        self.assertEqual(
            tables("CLOSURE")[2],
            [
                [
                    f"{row['fluence']:g}",
                    f"{group['source']['spot_mm']:g}",
                    f"{row['measured_um']:g}",
                    *(f"{row[k]['engine']['thickness_um']:.1f}" for k in ("boiling", "linear")),
                ]
                for group in record("closure")["blood"]["oct"]
                for row in group["rows"]
            ],
        )

    def test_radiometry_uses_end_of_emission_and_half_volume(self):
        def pair(values, decimals=2):
            return " / ".join(f"{v:.{decimals}f}" for v in values)

        data = record("radiometry")
        expected = []
        for case in data["cases"]:
            test = case["diagnostic"]
            sensors = test["radiometry"]
            self.assertEqual([s["depth_um"] for s in sensors], [15, 1000 / 22])
            rises = [s["after_pulse_20ms_c"] for s in sensors]
            spots = case["treatment"]
            self.assertEqual([s["spot_mm"] for s in spots], [8, 12])
            h = [s["half_epidermis_j_cm2"] for s in spots]
            coefficients = [[t * f / data["diagnostic_j_cm2"] for f in h] for t in rises]
            for spot, k in zip(spots, coefficients[0], strict=True):
                self.assertAlmostEqual(k, spot["k_star_c"])
            count = test["tiles_over_half"]
            label = f"{case['melanin']:.1%}" + (" (separate)" if count else "")
            expected.append(
                [
                    label,
                    pair(rises),
                    str(count),
                    pair(h),
                    *(pair(values, 1) for values in coefficients),
                ]
            )
        self.assertEqual(tables("CLOSURE")[3], expected)


class ValidationTables(unittest.TestCase):
    def test_normalised_errors_against_reference_plates(self):
        checks = record("transport")["checks"]
        expected = []
        for key, name, precision in (
            ("van_de_hulst_R", "van de Hulst reflectance", 5),
            ("van_de_hulst_T", "van de Hulst transmittance", 5),
            ("giovanelli_total", "Giovanelli total reflectance", 4),
        ):
            r = checks[key]
            error = (r["estimate"] - r["reference"]) / r["se"]
            expected.append(
                [name, f"{r['reference']:.{precision}f}", f"{r['estimate']:.6f}", f"{error:+.2f}"]
            )
        self.assertEqual(tables("VALIDATION")[0], expected)

    def test_constant_temperature_thresholds(self):
        exposures = record("shock")["isothermal"]
        self.assertEqual([r["ms"] for r in exposures], [1.5, 3, 10, 40, 1000])
        self.assertEqual(
            tables("VALIDATION")[1],
            [
                [name, *(f"{r[key]:.2f}" for r in exposures)]
                for name, key in (("Former bulk skin model", "bulk_c"), ("Two rates", "vhs_c"))
            ],
        )

    def test_different_endpoints_at_each_delay(self):
        wall = record("vessels")["dierickx"]
        self.assertEqual(wall["delays_ms"], [0.1, 1, 3, 10])
        runs = [[r["single_j_cm2"], *r["combined_j_cm2"]] for r in wall["by_diameter"]]
        self.assertEqual(
            tables("VALIDATION")[2],
            [
                ["Human purpura", *PURPURA],
                ["First vapour", *vapour_by_delay(record("phase")["dierickx"])],
                [
                    "First wall cell at Ω ≥ 1, boiling off",
                    *(f"{mean(values):.2f}" for values in zip(*runs, strict=True)),
                ],
            ],
        )

    def test_norvang_includes_all_eight_combinations_per_site(self):
        expected = []
        for group, label, observed in (
            ("covered", "Covered", ("15 (8–23)", "26 (23–27)", "41 (31–50)")),
            ("exposed", "Sun-exposed", ("12 (6–26)", "12 (8–26)", "21 (12–31)")),
        ):
            rows = [r for r in record("epidermis")["norvang"] if r["group"] == group]
            self.assertEqual(
                len({(r["beam_mm"], r["epidermis_mm"], r["basal_ratio"]) for r in rows}), 8
            )
            ranges = [
                interval([r["with_phase"][k] for r in rows])
                for k in ("half_thickness_j_cm2", "omega_one_j_cm2")
            ]
            expected.append([label, *observed, *ranges])
        self.assertEqual(tables("VALIDATION")[3], expected)

    def test_both_colour_fits(self):
        data = record("spectrum")
        labels = {"L>=60": "L* ≥ 60", "45<=L<60": "45 ≤ L* < 60", "L<45": "L* < 45"}
        expected = []
        for a, b in zip(data["alternative_3_33"], data["groups"], strict=True):
            self.assertEqual((a["group"], a["spectra"]), (b["group"], b["spectra"]))
            self.assertEqual((a["dermal_so2"], b["dermal_so2"]), (0.71, 0.47))
            expected.append(
                [
                    f"{labels[b['group']]}, {b['spectra']:,}",
                    f"{100 * a['melanosomes']:.2f} / {100 * a['dermal_blood']:.2f}",
                    f"{100 * a['rms']:.2f}",
                    f"{100 * b['melanosomes']:.1f} / {100 * b['dermal_blood']:.2f}",
                    f"{100 * b['rms']:.2f}",
                    interval([100 * x for x in b["within_group_sd_range"]]),
                ]
            )
        self.assertEqual(tables("VALIDATION")[4], expected)


class SkinGuides(unittest.TestCase):
    def test_all_tables_are_accounted_for_and_local_links_resolve(self):
        for topic, count in (("LIGHT", 6), ("PHASE", 5), ("VALIDATION", 5), ("CLOSURE", 4)):
            with self.subTest(topic=topic):
                name = f"SKIN_{topic}.md"
                contents = guide(topic)
                self.assertEqual(len(tables(topic)), count)
                self.assertIn(f"(../{name})", contents)
                self.assertIn(f"(en/{name})", (EN.parent / name).read_text())
                for href in re.findall(r"\]\(([^)]+)\)", contents):
                    if "://" not in href:
                        self.assertTrue((EN / href.split("#")[0]).is_file(), href)

    def test_examples_and_the_paired_refill_values_in_both_guides(self):
        data = record("refill")
        photos = data["pictures"]
        for folder in (EN, EN.parent):
            page = folder / "SKIN_LIGHT.md"
            contents = page.read_text()
            examples = re.findall(r"```python\n(.*?)```", contents, re.S)
            self.assertEqual(len(examples), 2)
            compile("\n".join(examples), str(page), "exec")
            for name in ("fresh", "exposed", "left_only"):
                for region in photos[name]:
                    self.assertIn(f"{region['lab'][1]:.2f}", contents)
            for trial in data["wall_pulse_end"]:
                for key in ("fresh_c", "second_c", "cold_replay_c"):
                    self.assertIn(f"{trial[key]:.2f}°C", contents)
