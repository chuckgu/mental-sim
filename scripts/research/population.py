"""Compare assumed strut variability and dependence without particle sampling."""

import json
from itertools import product
from drillbench.studio.cut import Layer
from drillbench.studio.fragments import FragmentLaw
from drillbench.studio.population import Population


def report():
    rows = []
    for (d, s), width, rho in product(
        ((0.2607, 0.9844), (0.2193, 0.7745), (0.13035, 0.4922)),
        (1.0, 1.5, 2.0, 3.0, 4.0),
        (-0.5, 0.0, 0.5),
    ):
        grain = Population(FragmentLaw(d, s), width, rho)
        rows.append(
            dict(
                mean_thickness_mm=d,
                mean_span_mm=s,
                assumed_width=width,
                log_correlation=rho,
                coarse_mineral_fraction=grain.spectrum(Layer.TRABECULAR, 1.5).coarse,
            )
        )
    return dict(
        source="https://doi.org/10.1007/s11517-021-02465-0",
        table=2,
        dispersion_of_means_mm=[0.0295, 0.1321],
        chip_um=1.5,
        default_strut_bins=Population().struts,
        hypotheses=rows,
    )


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
