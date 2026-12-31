"""Can the native lattice alone turn a parallel slab into a wedge?

These binary phantoms isolate centre sampling, interpolation, smoothing and
projection. They do not model CT acquisition, intensity noise or annotation.
"""

import numpy as np

from drillbench.studio.laminar_window import (
    Frame,
    Site,
    TOOL_RADIUS,
    TRAVEL_MM,
    RangeError,
    axis_frame,
    extract,
    metrics,
    uncertainty,
)

PHASES = (0.0, 0.25, 0.5, 0.75)


def span(slope):
    """Exact max minus min of a linear height field on the swept footprint."""
    return float(2 * TOOL_RADIUS * np.linalg.norm(slope) + TRAVEL_MM * abs(slope[1]))


def raster(to_tool, center, intercepts, slopes, phase):
    """Sample two known planes on a translated grid, then extract as for CT."""
    a = np.asarray(to_tool)
    gradients = np.column_stack((-np.asarray(slopes), np.ones(2))) @ a
    # Shift both surfaces together. In voxel coordinates the direction is
    # normal to the central plane. The same physical slab has four phases.
    normal = gradients.mean(0)
    pad = np.ceil(np.abs(np.linalg.inv(a)) @ [10.0, 11.0, 50.0]).astype(int) + 3
    anchor = pad + np.mod(center, 1.0) + phase * normal / np.linalg.norm(normal)
    pos = np.ogrid[tuple(slice(2 * p + 1) for p in pad)]

    def field(g):
        return sum(w * (i - c) for w, i, c in zip(g, pos, anchor, strict=True))

    inside = (field(gradients[0]) <= intercepts[0]) & (
        field(gradients[1]) >= intercepts[1]
    )
    # Choose a frame with exactly this voxel-to-tool matrix.
    frame = Frame(anchor, np.eye(3), axis_frame(1) @ a, 0.0)
    site = Site(1, np.zeros(3), -20.0, 20.0, 0.0)
    return extract(inside.astype("u1"), 1, frame, site).sheet


def controls(frame, site, p, stats):
    """Same centre, orientation and sampling as one development measurement."""
    s = p.sheet
    i, j = (dim // 2 for dim in s.outer.shape)
    intercepts = np.array([s.outer[i, j], s.inner[i, j]])
    slopes = np.array([stats["outer_slope"], stats["inner_slope"]])
    mean = np.tile(slopes.mean(0), (2, 1))
    center = frame.center + np.linalg.solve(frame.basis, frame.axes @ site.origin)
    cases = {}
    for name, gradients in (("parallel", mean), ("wedge", slopes)):
        values = []
        for phase in PHASES:
            try:
                toy = raster(p.to_tool, center, intercepts, gradients, phase)
                m = metrics(toy)
                tol = uncertainty(toy, p.to_tool)
            except RangeError as exc:
                values.append(dict(phase=phase, missing=str(exc)))
                continue
            values.append(
                dict(
                    phase=phase,
                    range_mm=m["range_mm"],
                    inner_span_mm=m["inner_span_mm"],
                    min_range_mm=tol["min_range_mm"],
                    min_inner_span_mm=tol["min_inner_span_mm"],
                    between_deg=m["between_deg"],
                )
            )
        cases[name] = dict(
            true_range_mm=span(gradients[0] - gradients[1]),
            true_inner_span_mm=span(gradients[1]),
            samples=values,
        )
    return cases
