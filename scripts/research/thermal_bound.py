"""How cold could a neighbourhood of the first vessel be in this discrete model?

Replace every exterior neighbour with a perfect bath at the inlet temperature.
This is a one-sided diagnostic of the assigned source, not a second heat engine.
"""

from dataclasses import dataclass
import math
import numpy as np
from scipy.sparse import coo_matrix

from drillbench.studio.thermometry import Tissue, PROPERTIES, neural, MAX_C


@dataclass
class Energy:
    temperature: np.ndarray
    supplied_j: float
    cooling_j: float
    stored_j: float
    vapor_j: float
    nerve_dose: float

    @property
    def error(self):
        return abs(
            math.fsum((self.supplied_j, -self.cooling_j, -self.stored_j, -self.vapor_j))
        ) / max(
            1.0e-15, self.supplied_j, self.cooling_j, abs(self.stored_j), self.vapor_j
        )


class ColdBath:
    """Explicit finite volumes on the solid cells of a cropped subdomain.

    The internal conductance is the series sum of two half-cell resistances.
    At every exterior face the *entire* resistance is one solid half-cell.
    The inactive volume is held at the bath temperature and stores no energy.
    """

    def __init__(self, labels, pitch_mm, dt, *, cover=None):
        shape = labels.shape
        if (
            labels.ndim != 3
            or labels.dtype.kind not in "iu"
            or not (
                math.isfinite(pitch_mm)
                and pitch_mm > 0
                and math.isfinite(dt)
                and dt > 0
            )
        ):
            raise ValueError("Invalid labels, pitch or time step")
        if cover is None:
            cover = np.zeros(shape)
        if cover.shape != shape or not np.all((cover >= 0.0) & (cover <= 1.0)):
            raise ValueError("Invalid contact mask")
        here = labels != 0
        if not here.any() or not np.isin(labels[here], list(PROPERTIES)).all():
            raise ValueError("Missing material properties")
        self.active = here
        self.deep = np.isin(labels, [Tissue.NERVE, Tissue.FAT])
        self.dt = dt
        self.nerve = labels[here] == Tissue.NERVE
        count = int(here.sum())
        number = np.full(shape, -1)
        number[here] = np.arange(count)
        table = np.zeros((len(Tissue), 2))
        for i, p in PROPERTIES.items():
            table[i] = [
                p.capacity_j_mm3_k * pitch_mm**3,
                2.0 * pitch_mm * 1.0e-3 * p.conductivity,
            ]
        self.capacity, half = table[labels[here]].T
        # Label -1 denotes both a liquid neighbour and an artificial truncation.
        ext = np.pad(number, 1, constant_values=-1)
        self.leak = np.zeros(count)
        rows = []
        cols = []
        values = []
        for direction in range(3):
            for side in (-1, 1):
                region = [slice(1, -1)] * 3
                start = 1 + side
                region[direction] = slice(start, start + shape[direction])
                neighbor = ext[tuple(region)][here]
                inside = neighbor != -1
                at = np.flatnonzero(inside)
                other = neighbor[inside]
                G = 1.0 / (1.0 / half[at] + 1.0 / half[other])
                rows.append(at)
                cols.append(other)
                values.append(G)
                exposed = half * (~inside)
                if direction == 2 and side == 1:
                    exposed *= 1.0 - cover[here]
                self.leak += exposed
        links = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(count, count),
        ).tocsr()
        outgoing = np.asarray(links.sum(axis=1)).ravel() + self.leak
        self.self_weight = 1.0 - dt * outgoing / self.capacity
        if self.self_weight.min() < 0.0:
            raise ValueError("Time interval invalidates monotone comparison")
        self.operator = links.multiply((dt / self.capacity)[:, None]).tocsr()
        self.operator.setdiag(self.self_weight)
        self.minimum_weight = float(self.self_weight.min())

    def run(self, watts, steps):
        if (
            not isinstance(steps, int)
            or steps <= 0
            or watts.shape != self.active.shape
            or not np.all(np.isfinite(watts) & (watts >= 0.0))
            or np.any(watts[~self.active])
        ):
            raise ValueError("Invalid source or pulse length")
        cells = watts[self.active]
        power = cells * self.dt / self.capacity
        above = np.full_like(power, 12.0)
        heat = 0.0
        vapor = 0.0
        dose = np.zeros(self.nerve.sum())
        for _ in range(steps):
            heat += self.dt * (self.leak @ above)
            hot = self.operator @ above + power
            later = np.minimum(MAX_C - 25.0, hot)
            vapor += self.capacity @ (hot - later)
            if dose.size:
                dose += self.dt * neural(
                    25.0 + 0.5 * (above[self.nerve] + later[self.nerve])
                )
            above = later
        temp = np.full(self.active.shape, 25.0)
        temp[self.active] += above
        stored = float(self.capacity @ (above - 12.0))
        result = Energy(
            temp,
            float(cells.sum() * self.dt * steps),
            float(heat),
            stored,
            float(vapor),
            float(dose.max(initial=0.0)),
        )
        if not result.error <= 1.0e-6:
            raise RuntimeError("Unbalanced heat diagnostic")
        return result


def split(bath, src, steps, index):
    """Drop source terms only. Neither reduced calculation redistributes watts."""

    def one(watts):
        r = bath.run(watts, steps)
        return dict(
            sensor_floor_rise_c=float(r.temperature[index] - 37.0),
            nerve_floor_dose=r.nerve_dose,
            neighbourhood_j=r.supplied_j,
            removed_j=r.cooling_j,
            stored_j=r.stored_j,
            solid_vapor_j=r.vapor_j,
            heat_error=r.error,
        )

    all_power = one(src)
    lower = one(src * bath.deep)
    other = one(src * ~bath.deep)
    if (
        abs(
            lower["neighbourhood_j"]
            + other["neighbourhood_j"]
            - all_power["neighbourhood_j"]
        )
        > 1e-10
    ):
        raise RuntimeError("Incomplete power partition")
    for key in ("sensor_floor_rise_c", "nerve_floor_dose", "solid_vapor_j"):
        if max(lower[key], other[key]) > all_power[key] + 1e-10:
            raise RuntimeError("Source removal increased the predicted heat")
    return dict(all=all_power, deep=lower, remainder=other)


def frozen_geometry(access):
    """Repeat only the one-way mechanical preparation. No post-cut motion."""
    from drillbench.studio.coagulation import Vessels
    from drillbench.studio.probe_path import programme, TARGETS
    from drillbench.studio.window import outline
    from drillbench.studio.pressure_flow import carrier_interval

    insert = Vessels()
    dt = carrier_interval(access.box)
    for phase, contact, last in programme(True, dt):
        insert.step(contact, dt)
        if phase == "lower" and last:
            break
    if insert.released_paths != 2 or contact != TARGETS["first"]:
        raise ValueError("Unknown mechanical preparation")
    return outline(access.box, insert), insert.sites


def patch(gauge):
    """Keep all solid cells up to 2 mm horizontally and 3 mm vertically away."""
    g = gauge.g
    n = round(1.0 / g.box.pitch)
    region = tuple(
        slice(i - radius * n, i + radius * n + 1)
        for i, radius in zip(gauge.sensor, (2, 2, 3), strict=True)
    )
    if not all(
        0 <= s.start < s.stop <= length for s, length in zip(region, g.labels.shape)
    ):
        raise ValueError("Local diagnostic does not fit the simulation domain")
    return region, tuple(v - s.start for v, s in zip(gauge.sensor, region))


def compute(
    access, *, gaps=(2 / 3, 4 / 3, 2.0), depths=(0.3, 0.6, 1.2), shares=(0.2, 0.35, 0.5)
):
    from drillbench.studio.thermal_fixture import Fixture
    from drillbench.studio.window import PROBE, tool_mask
    from drillbench.studio.thermometry import Electrode
    from drillbench.studio.thermal_marks import RimGauge, contact_areas
    from drillbench.studio.probe_path import TARGETS
    from drillbench.studio.pressure_flow import carrier_interval

    h = access.box.pitch
    dt = carrier_interval(access.box)
    steps = round(1.0 / dt)
    if abs(steps * dt - 1) > 1e-10 or h not in (1 / 3, 1 / 6):
        raise ValueError("Only compare the registered one-second pulse")
    sheet, sites = frozen_geometry(access)
    tip = TARGETS["first"]
    for gap in gaps:
        g = Fixture.make(access.box, access.stock, sheet, sites, gap)
        wet = ~tool_mask(g.box, tip) & (g.labels[:, :, g.pad :] == 0)
        gauge = RimGauge(g)
        region, index = patch(gauge)
        labels = g.labels[region]
        if labels[index] != Tissue.FAT or not np.any(labels == Tissue.NERVE):
            raise ValueError("Missing comparison tissue")
        for depth in depths:
            electrode = Electrode(radius_mm=PROBE, penetration_mm=depth)
            q = g.load(tip, electrode, wet)
            m = contact_areas(g, tip, electrode, wet)
            for covered in (True, False):
                bath = ColdBath(
                    labels, h, dt, cover=q.cover[region] if covered else None
                )
                for share in shares:
                    w = 20.0 * share
                    src = w * q.tissue[region]
                    parts = split(bath, src, steps, index)
                    cell_w = float(src[index])
                    yield dict(
                        n=round(1.0 / h),
                        gap_mm=gap,
                        grid_gap_mm=g.grid_gap_mm,
                        depth_mm=depth,
                        share=share,
                        covered=covered,
                        area=m,
                        position_mm=gauge.position_mm,
                        minimum_weight=bath.minimum_weight,
                        sensor_direct_w=cell_w,
                        sensor_adiabatic_k_s=cell_w
                        / (h**3 * PROPERTIES[Tissue.FAT].capacity_j_mm3_k),
                        parts=parts,
                        nerve_direct_j=w * m["nerve_fraction"],
                        pulse_j=20.0,
                        saline_not_modelled_j=20.0 - w,
                        exterior_source_j=max(0.0, w - parts["all"]["neighbourhood_j"]),
                    )


def compare(rows, result):
    """The spatial bound applies only to a matching first 1 s pulse."""
    c = result["case"]
    if c["protocol"] != "long" or not c["cut"] or c["watts"] != 20:
        raise ValueError("Expected the first pulse in a long arm")
    matches = [
        r
        for r in rows
        if r["depth_mm"] == 0.6
        and all(r[k] == c[k] for k in ("gap_mm", "n", "covered", "share"))
    ]
    if len(matches) != 1:
        raise ValueError("Need exactly one comparison site")
    ref = matches[0]
    s = result["summary"]
    d = s["decision"]
    area = s["contact"]["first"]
    if (
        not np.allclose(
            s["comparison_position_mm"], ref["position_mm"], rtol=0.0, atol=1.0e-10
        )
        or area.keys() != ref["area"].keys()
        or any(abs(area[k] - ref["area"][k]) > 1.0e-10 for k in area)
        or abs(d["grid_gap_mm"] - ref["grid_gap_mm"]) > 1.0e-10
    ):
        raise ValueError("Different heated area or site")
    check = ref["parts"]["all"]
    margins = dict(
        temperature_margin_c=result["readout"]["rise_1s_c"]
        - check["sensor_floor_rise_c"],
        dose_margin=d["nerve_dose"] - check["nerve_floor_dose"],
        vapor_margin_j=d["energy"]["solid_vapor_j"] - check["solid_vapor_j"],
    )
    if not all(math.isfinite(v) and v >= -1.0e-7 for v in margins.values()):
        raise ValueError("Below discrete comparison bound")
    return margins


def main():
    import json
    from argparse import ArgumentParser
    from pathlib import Path
    from drillbench.studio.window import prepare
    from drillbench.studio.probe_path import refine

    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    access = prepare()
    rows = [row for a in (access, refine(access)) for row in compute(a)]
    args.out.write_text(
        json.dumps(
            dict(schema="drillbench.thermal-bound/1", rows=rows),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
