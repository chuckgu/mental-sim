"""Timed 10 mm pulses, local statistical precision and a 1 mm mesh audit.

Timings synchronise the device and include spray, light, heat and cooling.
Use independent seeds on the identical cold sample for the CV. A warm
second spot has a different medium and is not a repeat of that experiment.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from drillbench.engine import wp
from drillbench.skin import Laser, Spray, Beam, Resolution
from .skin_fixture import small, large, pulse


def stats(values):
    x = np.asarray(values, float)
    return dict(
        mean=float(x.mean()),
        sd=float(x.std(ddof=1)),
        minimum=float(x.min()),
        median=float(np.median(x)),
        p95=float(np.percentile(x, 95)),
        maximum=float(x.max()),
    )


def precision(tally):
    """Relative SD of an individual shot. Never divide by sqrt(repeats)."""
    data = np.asarray(tally)
    mean = data.mean(axis=0)
    if mean.min() <= 0:
        raise ValueError("Unobserved region")
    cv = data.std(axis=0, ddof=1) / mean
    return dict(
        regions=cv.size,
        cv=stats(cv),
        above_two_percent=int((cv > 0.02).sum()),
        weakest_j=float(mean.min()),
        worst=list(map(int, np.unravel_index(cv.argmax(), cv.shape))),
        by_region=cv.round(7).tolist(),
    )


def _temperature(q):
    # A clipped segment or a wall entirely inside another lumen has no
    # samples. Its undefined fraction times zero would still be NaN.
    present = q.volume_mm3 > 0
    volume = q.volume_mm3[present]

    def fraction(values):
        if not volume.size:
            return None
        return float(np.average(values[present], weights=volume))

    return dict(
        peak_c=float(q.peak_c[present].max()) if volume.size else None,
        minimum_c=float(q.minimum_c[present].min()) if volume.size else None,
        regions_outside_phase=int(q.outside_phase[present].sum()),
        at_boiling=fraction(q.fraction_at_boiling),
        vapor_mg=float(q.vapor_mg[present].sum()),
        cell_peak_sum_mg=float(q.cell_peak_sum_mg[present].sum()),
        dried=fraction(q.fraction_dried),
        below_freezing=fraction(q.fraction_below_freezing),
        max_omega=float(q.max_omega[present].max()) if volume.size else None,
        regions_over_half=int(np.sum(q.fraction_over_one[present] >= 0.5)),
        fraction_over_one=fraction(q.fraction_over_one),
    )


def benchmark(repeats=96, device="cuda:0"):
    def now():
        wp.synchronize_device(device)
        return perf_counter()

    cold = perf_counter()
    patch = large()
    run = Laser(patch, device=device)
    geometry = now() - cold
    start_seed = 96000
    beam = pulse()
    spray = Spray()
    meta = dict(
        device=wp.get_device(device).name,
        side_boundary=run.sides,
        warp=wp.__version__,
        setup_s=geometry,
        rays=run.rays,
        seed=start_seed,
        patch_mm=run.grid.width.tolist(),
        wavelength_nm=run.wavelength_nm,
        diameter_mm=beam.diameter_mm,
        fluence_j_cm2=beam.fluence_j_cm2,
        network_mm=patch.length_mm,
        vessel_diameters_mm=sorted(set(v.diameter_mm for v in patch.vessels)),
        optical_cells=patch.labels.size,
        xy_mm=patch.xy,
        dz_mm=patch.dz,
        thermal_cells=run.heat.size,
        detail_cells=run.nest.fine.size,
        boiling_c=run.heat.boiling_c,
        void_radius_um=run.bubbles.radius_um,
        void_fraction=run.bubbles.fraction,
        cooling_cells=run._coarse.heat.size,
    )

    def one(ms, seed, at=beam):
        start = now()
        shot = run.fire(at, ms, spray, seed=seed)
        run.wait(1.0 - 0.001 * ms)
        t = now()
        readout = run.damage()
        end = now()
        summary = dict(
            seconds=t - start,
            including_read_s=end - start,
            elapsed_s=run.time_s,
            ms=ms,
            seed=seed,
            incident_j=shot.light.incident_j,
            optical_extension_j=shot.light.deep_absorbed_j,
            to_heat_j=shot.light.absorbed_j,
            optical=shot.light.fractions(),
            heat=run.balance(),
            regions={k: _temperature(v) for k, v in readout.items()},
        )
        return summary, shot.light

    # Separate a possible first JIT, then use the actual task API.
    first, _ = one(6, 95)
    durations = {}
    for ms in (1.5, 20):
        run.reset()
        durations[str(ms)] = one(ms, 96000 + int(10 * ms) + repeats)[0]
    r = []
    epi = []
    vessel = []
    warm = []
    for i in range(repeats):
        run.reset()
        trial, light = one(6, start_seed + i)
        epi.append(light.epidermis_j)
        vessel.append(light.vessel_j)
        r.append(trial)
        # Estimate the extra cost of a second pulse on real altered
        # material. Keep these correlated shots out of the 96-shot CV.
        if i >= repeats - 12:
            second = one(6, start_seed + i + 2, Beam(10, 6, (1.0, 0.0)))[0]
            warm.append(second)
    begin = now()
    run.wait(9.0)
    gap = now() - begin
    return dict(
        settings=meta,
        first=first,
        contrasts=durations,
        overlap=warm[-1],
        overlap_timings=dict(
            seeds=[item["seed"] for item in warm],
            seconds=stats([item["seconds"] for item in warm]),
            including_read_s=stats([item["including_read_s"] for item in warm]),
            each_s=[round(item["seconds"], 6) for item in warm],
            each_including_read_s=[round(item["including_read_s"], 6) for item in warm],
            max_heat_residual=max(item["heat"]["relative"] for item in warm),
            max_light_residual=max(item["optical"]["error"] for item in warm),
        ),
        nine_second_wait=dict(seconds=gap, heat=run.balance()),
        resamples=repeats,
        seconds=stats([item["seconds"] for item in r]),
        including_read_s=stats([item["including_read_s"] for item in r]),
        each_s=[round(item["seconds"], 6) for item in r],
        each_including_read_s=[round(item["including_read_s"], 6) for item in r],
        max_heat_residual=max(item["heat"]["relative"] for item in r),
        max_light_residual=max(item["optical"]["error"] for item in r),
        example=r[0],
        epidermis=precision(epi),
        vessels=precision(vessel),
        blood_boiled_fraction=stats(
            [item["regions"]["blood"]["at_boiling"] for item in r]
        ),
        wall_peak_c=stats([item["regions"]["wall"]["peak_c"] for item in r]),
        wall_fraction_over_one=stats(
            [item["regions"]["wall"]["fraction_over_one"] for item in r]
        ),
    )


def scheduling(run):
    """Keep the same 6M original rays, including the splits in the halo."""
    beam = pulse()
    params = dict(
        seed=96000, rays=run.rays, branches=run._radii(beam, 595), sides=run.sides
    )
    transport = run.grid
    default = transport._compact
    a = []
    times = []
    try:
        for mode in (False, True):
            transport._compact = mode
            wp.synchronize_device(run.device)
            start = perf_counter()
            a.append(transport.shoot(beam, **params))
            wp.synchronize_device(run.device)
            times.append(perf_counter() - start)
    finally:
        transport._compact = default
    before, after = a
    for name in (
        "quanta",
        "resolved",
        "exits",
        "incident_map_j",
        "outside_rays",
        "reflected_j",
        "epidermis_j",
        "vessel_j",
    ):
        x, y = getattr(before, name), getattr(after, name)
        if name in ("quanta", "resolved"):
            x, y = x.numpy(), y.numpy()
        if not np.array_equal(x, y):
            raise ArithmeticError(f"Scheduling changed {name}")
    # Isolate the costly detailed solve on the *same* source. No film
    # in this microbenchmark. The timed exposure above includes spray.
    junction = run.nest.interior[1]
    common = junction.uniform
    thermal = []
    try:
        for table in (None, common):
            run.reset()
            junction.uniform = table
            wp.synchronize_device(run.device)
            t = perf_counter()
            run.heat.advance(0.020, nest=run.nest, light=after)
            wp.synchronize_device(run.device)
            split = perf_counter()
            run.heat.advance(0.025, nest=run.nest)
            wp.synchronize_device(run.device)
            thermal.append(dict(emission_s=split - t, cooling_s=perf_counter() - split))
            fields = [
                v
                for mesh in (run.heat, run.nest.fine)
                for v in (mesh.t, mesh.history, mesh.phase.vapor)
            ]
            if table is None:
                baseline = [a.numpy().copy() for a in fields]
            elif any(
                not np.array_equal(x.numpy(), y) for x, y in zip(fields, baseline)
            ):
                raise ArithmeticError("Stencil cache changed a thermal field")
    finally:
        junction.uniform = common
        run.reset()
    return dict(
        stencil_reference=thermal[0],
        stencil_cached=thermal[1],
        common_fraction=float(common.numpy().mean()),
        serial_paths_s=times[0],
        regrouped_paths_s=times[1],
        bitwise_equal=True,
        photons=run.rays,
        packets=sum(transport.population),
    )


def components(run):
    """Synchronous diagnostic outside the timed series.

    Replay the same inputs with barriers between operations. Keep the
    production cooling interval intact, including the coolant expiry and
    possible deferral of thermal grid changes during condensation.
    """

    def now():
        wp.synchronize_device(run.device)
        return perf_counter()

    def one(beam, seed):
        start = now()
        run._spray(Spray(), beam)
        run._resolve()
        ready = now()
        nm = run.wavelength_nm
        field = run._optics(nm).shoot(
            beam,
            rays=run.rays,
            seed=seed,
            branches=run._radii(beam, nm),
            sides=run.sides,
        )
        absorbed = now()
        run._illuminate(field, 0.006)
        off = now()
        run.wait(0.994)
        cooled = now()
        run.damage()
        read = now()
        return dict(
            seed=seed,
            elapsed_s=run.time_s,
            packets=sum(run.grid.population),
            spray_s=ready - start,
            light_s=absorbed - ready,
            pulse_heat_s=off - absorbed,
            cooling_s=cooled - off,
            readout_s=read - cooled,
            total_s=read - start,
            heat=run.balance(),
            optical=field.fractions(),
        )

    profile = []
    for seed in range(96000, 96003):
        run.reset()
        profile.append(
            dict(
                initial=one(pulse(), seed),
                repeat=one(Beam(10, 6, (1.0, 0.0)), seed + 2),
            )
        )
    run.reset()
    return profile


def camera(run):
    """Time the optional RGB observation separately on the same device."""
    run.reset()
    timings = []
    for i, seed in enumerate((3030, 3062)):
        if i:
            run.fire(pulse(), 6, Spray(), seed=96000)
            run.wait(0.1 - run.time_s)
        before = run.time_s, run.shots, run.balance()
        wp.synchronize_device(run.device)
        start = perf_counter()
        photo = run.picture(seed=seed)
        pixels = photo.rgb
        wp.synchronize_device(run.device)
        seconds = perf_counter() - start
        if before != (run.time_s, run.shots, run.balance()):
            raise ArithmeticError("Thermal history changed during a virtual probe")
        timings.append(
            dict(
                elapsed_s=run.time_s,
                seconds=seconds,
                seed=photo.seed,
                nm=photo.wavelengths_nm,
                rays_per_band=run.rays,
                shape=pixels.shape,
                residual=max(x["error"] for x in photo.energy),
            )
        )
    run.reset()
    return timings


def stress(device):
    """Repeat one fixed exposure with 16 times the photons, never refit it.

    Keep the original first photons for a paired comparison. Clock splitting
    is a separate experiment, with exactly the same photon paths.
    """
    run = Laser(large(), device=device)
    results = dict(
        scheduling=scheduling(run), components=components(run), camera=camera(run)
    )
    for name, count in (("original", 1), ("tick", 1), ("dense", 16)):
        run.reset()
        wp.synchronize_device(device)
        start = perf_counter()
        s = run.fire(pulse(), 6, Spray(), seed=96000, rays=count * run.rays)
        if name == "tick":
            # Laser onset at 50 ms. The policy acts at 0, .1, ... 1.0 s.
            for i in range(1, 11):
                run.wait(i * 0.1 - run.time_s)
        run.wait(1 + s.start_s - run.time_s)
        readout = run.damage()
        wp.synchronize_device(device)
        seconds = perf_counter() - start
        results[name] = dict(
            seconds=seconds,
            elapsed_s=run.time_s,
            rays=s.light.rays,
            heat=run.balance(),
            optical=s.light.fractions(),
            epidermis_j=float(s.light.epidermis_j.sum()),
            vessel_j=float(s.light.vessel_j.sum()),
            regions={k: _temperature(v) for k, v in readout.items()},
        )
    return results


def fine_check(device, fluence=3.0):
    # The three 10 um meshes receive the very same optical collisions. Even
    # outside the refinement box the reference runs at 10 um in XYZ.
    cases = []
    for ms in (1.5, 6.0):
        reference = None
        for name, res, h in (
            ("uniform", None, 0.01),
            ("nested", Resolution(), 0.01),
            ("merged", Resolution(vessel_margin_mm=None), 0.01),
            ("task_pitch", Resolution(), 0.020),
            ("coarser_xy", Resolution(), 0.025),
            ("finer_xy", Resolution(), 0.0125),
        ):
            patch = small(h, 0.01)
            run = Laser(
                patch, device=device, resolution=res, wavelength_nm=585, seed=1234
            )
            shot = run.fire(pulse(1.0, fluence), ms, Spray())
            run.wait(1.0 - 0.001 * ms)
            readout = run.damage()
            e = shot.light
            totals = np.r_[e.epidermis_j.ravel(), e.vessel_j]
            if reference is None:
                reference = totals
            cases.append(
                dict(
                    ms=ms,
                    mesh=name,
                    xy_mm=h,
                    clock_s=run.time_s,
                    optical=e.fractions(),
                    heat=run.balance(),
                    max_energy_diff_j=float(abs(totals - reference).max()),
                    wall_samples=float(
                        np.nanmean(readout["wall"].samples.fraction_over_one)
                    ),
                    wall_hit_sites=int(np.sum(readout["wall"].samples.omega >= 1.0)),
                    wall_valid_sites=int(
                        np.isfinite(readout["wall"].samples.omega).sum()
                    ),
                    regions={k: _temperature(v) for k, v in readout.items()},
                )
            )
    return dict(
        rays=run.rays,
        seed=1234,
        fluence_j_cm2=fluence,
        wavelength_nm=585,
        diameter_mm=1.0,
        dz_mm=patch.dz,
        cases=cases,
    )


def cooling(device):
    """Does early spatial averaging attribute hot blood to cooler wall?"""
    patch = large()
    results = []
    for hold in (0.008, 0.025, 0.055, 0.10):
        res = Resolution(vessel_hold_s=hold, cooldown_s=max(0.035, hold + 0.010))
        run = Laser(patch, device=device, resolution=res)
        run.fire(pulse(), 6, Spray())
        run.wait(1.0 - 0.006)
        readout = run.damage()
        results.append(
            dict(
                hold_s=hold,
                heat=run.balance(),
                regions={k: _temperature(v) for k, v in readout.items()},
            )
        )
        del run
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=96)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.repeats < 2:
        p.error("need at least two independent seeds")
    data = dict(
        large=benchmark(a.repeats, a.device),
        small=fine_check(a.device),
        transition=fine_check(a.device, 15.0),
        cooling=cooling(a.device),
        controls=stress(a.device),
    )
    result = json.dumps(data, indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(result + "\n")
    else:
        print(result)
