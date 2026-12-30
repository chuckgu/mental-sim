"""Sensitivity to the unresolved mineral fraction and strut geometry."""

import json
from itertools import product

from drillbench.studio.cut import Layer
from drillbench.studio.material import Composition
from drillbench.studio.fragments import FragmentLaw, chip_um


def report():
    rows = []
    for t, c, m in product((0.082, 0.133, 0.194), (0.85, 0.95, 1.0), (0.25, 0.5, 0.75)):
        params = Composition(t, c, m)
        rows.append(
            dict(
                assumed_mix=m,
                mineral=params.mineral.tolist(),
                marrow=(1 - params.mineral).tolist(),
                work_scale=params.work_scale.tolist(),
            )
        )
    h = chip_um(4, 40000, 4)
    geometry = []
    for d, s in product((0.2607, 0.2193, 0.2607 * 0.5), (0.9844, 0.7745, 0.9844 * 0.5)):
        law = FragmentLaw(thickness_mm=d, spacing_mm=s)
        geometry.append(
            dict(
                thickness_mm=d,
                spacing_mm=s,
                strut_mm=law.strut_mm,
                coarse_mineral_share=law.spectrum(Layer.TRABECULAR, h).coarse,
            )
        )
    return dict(
        source="https://doi.org/10.1007/s11517-021-02465-0",
        table=2,
        assumptions=True,
        layers=[m.name for m in Layer],
        reference_h_um=h,
        geometry=geometry,
        mixtures=rows,
    )


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
