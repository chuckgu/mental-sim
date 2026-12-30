"""Reproduce a six-condition fit and three held-out checks on dry bovine grinding."""

from dataclasses import asdict
import json
import math

from drillbench.studio.cut import Layer
from drillbench.studio.fragments import COARSE_MM, FragmentLaw, chip_um
from drillbench.studio.grinding import observations, fit, observed_energy


def sensitivity():
    results = []
    for strength in (0.0, 0.3, 0.6, 0.9):
        for overload in (0.0, 0.15, 0.30, 0.45):
            law = FragmentLaw(strut_limit=strength, overload_limit=overload)
            values = []
            for feed, rpm, edges in ((2, 60000, 8), (4, 40000, 4), (7, 20000, 2)):
                h = chip_um(feed, rpm, edges)
                levels = {m.name: law.spectrum(m, h).coarse for m in Layer}
                values.append(
                    dict(
                        feed_mm_s=feed,
                        rpm=rpm,
                        edges=edges,
                        chip_um=h,
                        coarse_volume_fraction=levels,
                        cortex_impact_150um=law.spectrum(
                            Layer.CORTEX, h, impact_um=150
                        ).coarse,
                    )
                )
            results.append(
                dict(strut_limit=strength, overload_limit=overload, values=values)
            )
    return results


def report():
    train = [row for row in observations() if row.split == "fit"]
    model = fit(train)
    results = []
    for row in observations():
        prediction = model.coupon(row)
        target = dict(ft_n=row.ft_n, fn_n=row.fn_n, tmax_c=row.tmax_c)
        results.append(
            dict(
                id=row.id,
                split=row.split,
                observed=target,
                predicted=prediction,
                inferred_j_mm3=observed_energy(row),
                error={k: prediction[k] - v for k, v in target.items()},
            )
        )
    metrics = {}
    for split in ("fit", "check"):
        scores = [r for r in results if r["split"] == split]
        metrics[split] = dict(ids=[r["id"] for r in scores])
        for k in ("ft_n", "fn_n", "tmax_c"):
            e = [r["error"][k] for r in scores]
            metrics[split][k] = dict(
                mae=sum(map(abs, e)) / len(e),
                rmse=math.sqrt(sum(v * v for v in e) / len(e)),
                max_abs=max(map(abs, e)),
            )
    return dict(
        source="https://doi.org/10.3390/s20113325",
        table=2,
        condition="dry bovine femur, transverse 4 mm diamond bur",
        coefficients=asdict(model),
        metrics=metrics,
        coupons=results,
        fragment_assumptions=asdict(FragmentLaw()),
        coarse_threshold_mm=COARSE_MM,
        strut_equivalent_mm=FragmentLaw().strut_mm,
        assumed_spectra=sensitivity(),
    )


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
