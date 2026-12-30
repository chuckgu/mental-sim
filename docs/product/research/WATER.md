# Wet lamina · research fixture

**`atlas-l4-saline/1` · `l4-lavage/1`**. Synthetic submerged coupon. No clinical
limits or patient data. The [dry M1 run](LAMINA.md) and its traces keep their own
exact schedule. This task reads `drillbench.cut/2` and records each accepted
mechanical interval, including any refinement, in order.

## A reproducible opening

The last commanded entry is 0.85 mm instead of the nominal 0.75 mm. The additional
0.10 mm is a fixture choice to overcome simulated arm deflection. Across the
15 dry default combinations six failed to open with exactly 6 mm commanded depth.
Neither the reaction model nor the specimen thickness was adjusted. The tip still
comes from the arm and contact solve. A failed run stays closed.

A sparse log records erosion through the 0.5 solid contour. In each column the
last basal cell remains a hydraulic barrier until the **sum** of residual solid
thicknesses drops below 1e−8 mm, as in M1. The aperture below is its projected
through area, before subtracting a tool or accounting for flow resistance.

```sh
python -m scripts.research.wet_path --workers 4
```

[15 fluted combinations](../../../benchmarks/wet-path.json), Z = 4, 8, 12 and
K = 0.3, 0.5, 1, 1.5, 2.5, at the default 1/3 mm and 2 ms. All 15 opened at
14.414–14.422 s without a load alarm. Excess travel projected along the stored
deflection was 0.0196–0.0252 mm over the next 100 ms. Final open area was
2.33–3.89 mm². Each first open column was checked against the dry controller's
breakthrough event. The variation in open area remains relevant to washout.
