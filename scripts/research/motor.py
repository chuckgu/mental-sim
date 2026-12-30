"""Rotor sensitivity. The six commands stay fixed across all discretisations."""

from concurrent.futures import ProcessPoolExecutor
import json
from .drive import press
from drillbench.studio.servo import Support


def conditions(mu):
    return [
        (name, w, rpm, mu)
        for name in ("size:bite", "size-slip:speed")
        for w, rpm in ((60.0, 20000.0), (120.0, 60000.0), (60.0, 60000.0))
    ]


def check_group(args):
    law, w, rpm, mu = args
    runs = []
    for dt in (0.004, 0.002, 0.001, 0.0005):
        row = press(
            law=law,
            feed=7.0,
            depth=3.5,
            rpm=rpm,
            dt=dt,
            watts=w,
            support=Support(mu=mu),
        )
        runs.append(
            [
                dt,
                row["lowest_rpm"],
                row["stalled_s"] > 0.0,
                row["deepest_mm"],
                row["largest_blocked_mm"],
            ]
        )
    low = [d[1] for d in runs]
    return dict(
        law=law,
        watts=w,
        rpm=rpm,
        mu=mu,
        equal_stall=len(set(d[2] for d in runs)) == 1,
        rpm_spread=(max(low) - min(low)) / max(low) if max(low) > 0.0 else 0.0,
        max_overlap_mm=max(d[4] for d in runs),
        rows=runs,
    )


def severe(args):
    law, watts, rpm, h, dt = args
    data = press(
        law,
        h,
        dt,
        feed=7.0,
        rpm=rpm,
        depth=3.0 if rpm == 8000.0 else 3.5,
        watts=watts,
        audit=True,
    )
    return {
        k: data[k]
        for k in (
            "law",
            "watts",
            "rpm",
            "distance_mm",
            "h_mm",
            "dt_s",
            "peak_force_n",
            "lag_mm",
            "deepest_mm",
            "largest_blocked_mm",
            "limited_s",
            "lowest_rpm",
            "balance_n",
        )
    }


def report():
    jobs = [x for mu in (0.1, 0.2, 0.3, 0.4, 0.5) for x in conditions(mu)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(check_group, jobs))
        tests = [
            (law, w, rpm, h, dt)
            for law in ("size:bite", "size-slip:speed")
            for w in (60.0, 120.0)
            for rpm in (8000.0, 20000.0, 60000.0)
            for h, dt in ((1 / 3, 0.002), (1 / 3, 0.001), (1 / 6, 0.002))
            if h >= 0.3 or rpm == 20000.0
        ]
        audited = list(pool.map(severe, tests))
    return dict(
        fields=["dt_s", "lowest_rpm", "stalled", "deepest_mm", "overlap_mm"],
        conditions=results,
        audited=audited,
    )


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
