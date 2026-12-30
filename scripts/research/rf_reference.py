"""Compare the immersed field and a cooled specimen to an independent calculation.

Neither the boundary nor the rectangular crop is a model of irrigation.
"""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix

from drillbench.studio.bioheat import arrays, max_step
from drillbench.studio.rf_domain import layout, Tip, LocalGrid, reserve, flash
from drillbench.studio.rf_drive import Drive
from drillbench.studio.rf_media import FAT_S_M, Tissue, PROPERTIES
from drillbench.studio.thermometry import kinetic, neural
from drillbench.studio.probe_path import TARGETS, refine
from drillbench.studio.thermal_fixture import Fixture
from drillbench.studio.thermal_marks import RimGauge
from drillbench.studio.window import prepare
from .thermal_bound import frozen_geometry


class Bath:
    """Cropped solid with insulated cut box faces and fixed liquid temperature."""

    def __init__(self, labels, h, dt):
        cap, links = arrays(labels, h)
        self.labels = labels
        self.solid = mask = labels != 0
        self.active = labels[mask]
        self.cap = cap[mask]
        self.dt = dt
        self.limit = reserve(labels, h)[mask]
        self.vapor = np.zeros_like(self.cap)
        self.temp = np.where(mask, 37.0, 25.0)
        self.omega = np.zeros_like(self.cap)
        self.nerve = self.active == Tissue.NERVE
        self.dose = np.zeros(self.nerve.sum())
        self.dry = np.zeros_like(mask)
        self.tissue_j = self.removed_source_j = self.extracted = 0.0
        self.thermogram = np.full_like(self.cap, 12.0)
        self.sensor_time = None

        index = np.full(mask.shape, -1, dtype=np.int32)
        index[mask] = np.arange(len(self.cap))
        counts = np.zeros_like(labels, dtype=np.uint8)
        edges = []
        for axis in range(3):
            # Count only existing neighbours. The outside of the crop
            # does not touch the thermostatted bath.
            present = np.moveaxis(mask, axis, 0)
            b = np.moveaxis(counts, axis, 0)
            b[:-1] += ~present[1:]
            b[1:] += ~present[:-1]
            conduction = np.moveaxis(links[..., axis], axis, 0)[:-1]
            ids = np.moveaxis(index, axis, 0)
            take = conduction > 0
            edges.append((ids[:-1][take], ids[1:][take], conduction[take]))
        u, v, g = [np.concatenate(t) for t in zip(*edges, strict=True)]
        table = np.zeros(len(Tissue))
        for t, p in PROPERTIES.items():
            table[t] = 2 * h * 1e-3 * p.conductivity
        loss = counts * table[labels]
        if not (0 < dt <= max_step(cap, links, loss)):
            raise ValueError("Invalid explicit step")
        self.sink = loss[mask]
        n = len(self.cap)
        conduct = coo_matrix((g, (u, v)), shape=(n, n)).tocsr()
        conduct = conduct + conduct.T
        total = np.asarray(conduct.sum(axis=1)).ravel() + self.sink
        self.op = conduct.multiply((dt / self.cap)[:, None]).tocsr()
        self.op.setdiag(1 - dt * total / self.cap)

    def step(self, watts):
        if (
            watts.shape != self.temp.shape
            or not np.all(watts >= 0)
            or not np.isfinite(watts.sum())
        ):
            raise ValueError("Invalid power map")
        src = watts[self.solid]
        tissue = float(src.sum())
        self.tissue_j += tissue * self.dt
        self.removed_source_j += (float(watts.sum()) - tissue) * self.dt
        self.extracted += self.dt * float(self.sink @ self.thermogram)
        next_temp = 25.0 + self.op @ self.thermogram + self.dt * src / self.cap
        temp, taken = flash(next_temp, self.cap, self.limit, self.vapor)
        self.vapor = np.minimum(self.limit, self.vapor + taken)
        self.dry[self.solid] = self.vapor >= self.limit
        mid = np.minimum(100.0, 0.5 * (25.0 + self.thermogram + temp))
        self.dose += self.dt * neural(mid[self.nerve])
        self.omega += self.dt * kinetic(mid)
        self.temp[self.solid] = temp
        self.thermogram = temp - 25.0

    @property
    def error(self):
        residual = (
            self.tissue_j
            - self.extracted
            - float((self.thermogram - 12.0) @ self.cap)
            - float(self.vapor.sum())
        )
        return abs(residual) / max(
            1.0e-10, self.tissue_j, self.extracted, float(12.0 * self.cap.sum())
        )

    def summary(self, grid, sensor):
        axes = np.ix_(*grid.axes)
        near = np.hypot(*axes[:2]) <= 0.5
        hot = np.zeros_like(self.solid)
        hot[self.solid] = self.omega >= 1.0
        maximum = (hot & near).sum(axis=2).max()
        return dict(
            tissue_j=self.tissue_j,
            solid_vapor_j=float(self.vapor.sum()),
            unheated_liquid_source_j=self.removed_source_j,
            bath_removed_j=self.extracted,
            heat_error=self.error,
            dry_cells=int(self.dry.sum()),
            max_spent=float((self.vapor / self.limit).max()),
            sensor_rise_c=float(self.temp[sensor]) - 37.0,
            neural_exposure=float(self.dose.max(initial=0.0)),
            heated_column_mm=float(grid.pitch_mm * maximum),
        )


def targets():
    """Independent results. Only initial tissue share and 1 s rise have gates."""
    data = {}
    for shape, dry, wet in (
        ("coaxial", 4.9, (3.7, 8.0, 0.25, 0.9, 2.6, 5.5)),
        ("split", 7.3, (4.9, 24.9, 2.5, 4.0, 4.7, 22.3)),
    ):
        data[3, shape, 0.0] = (dry, None)
        for j, d in enumerate((0.0, 0.88)):
            data[6, shape, d] = (wet[j], wet[j + 2])
            data[12, shape, d] = (wet[j + 4], None)
    return data


def validate(rows):
    selected = [
        r
        for r in rows
        if r["extent"] == "reference"
        and r["fat_s_m"] == FAT_S_M
        and r["duration_s"] in (0.0, 1.0)
    ]
    index = {(r["n"], r["shape"], r["closure_mm"]): r for r in selected}
    if len(index) != 12 or len(selected) != 12:
        raise ValueError("Expected all twelve reference geometries")
    errors = []
    for k, (v, t) in targets().items():
        r = index[k]
        delta = 100 * r["initial"]["tissue"] - v
        rise = None if t is None else r["pulse"]["sensor_rise_c"] - t
        errors.append(
            dict(
                n=k[0],
                shape=k[1],
                closure_mm=k[2],
                difference_pp=delta,
                difference_c=rise,
                passed=bool(abs(delta) <= 3 and (rise is None or abs(rise) <= 2)),
            )
        )
    return errors


def shares(q, geometry):
    tag = geometry.labels
    f = q.fractions
    return dict(
        tissue=float(f[tag >= int(Tissue.VESSEL)].sum()),
        saline=float(f[geometry.wet].sum()),
        csf=float(f[tag == Tissue.WATER].sum()),
        fat=float(f[tag == Tissue.FAT].sum()),
        nerve=float(f[tag == Tissue.NERVE].sum()),
        vessel=float(f[tag == Tissue.VESSEL].sum()),
        impedance_ohm=q.impedance_ohm,
    )


def pulse(
    fixture, n, shape, closure, *, seconds=1.0, fat_s_m=FAT_S_M, extent="reference"
):
    centre = TARGETS["first"].tip_mm
    factor = round(n * fixture.box.pitch)
    if factor not in (1, 2) or (factor != 1 and seconds > 0) or not 0 <= seconds <= 3:
        raise ValueError("Incompatible thermal and electrical resolution")
    if extent == "reference":
        box = (
            dict(half_mm=3, bottom=-10, top=-2.6)
            if n == 12
            else dict(half_mm=4, bottom=-11, top=-2.2)
        )
    elif extent == "local":
        box = dict(half_mm=3)
    else:
        raise ValueError("Unknown boundary extent")
    grid = LocalGrid.at(fixture, centre, factor=factor, **box)
    if not np.isclose(grid.pitch_mm * n, 1):
        raise ValueError("Inconsistent electrical spacing")
    geom = layout(grid.material, grid.axes, Tip(shape, closure))
    source = Drive(geom, grid.pitch_mm, fat_s_m=fat_s_m)
    saline = np.zeros_like(geom.labels, float)
    dt = min(0.001, 0.003 * grid.pitch_mm)
    init = np.where(geom.labels > 0, 37.0, 25.0)
    status = source.update(0, init, np.zeros_like(geom.wet), saline)
    start = shares(status, geom)
    result = None
    if seconds:
        gauge = RimGauge(fixture)
        idx = grid.position(gauge.sensor)
        if geom.labels[idx] != Tissue.FAT:
            raise ValueError("Lost fat probe")
        thermal = Bath(geom.labels, grid.pitch_mm, dt)
        formed = None
        steps = round(seconds / dt)
        if abs(steps * dt - seconds) > 1e-9:
            raise ValueError("Pulse time does not fit")
        for i in range(steps):
            status = source.update(i * dt, thermal.temp, thermal.dry, saline)
            thermal.step(status.watts(20.0))
            if formed is None and np.any(thermal.omega >= 1.0):
                formed = (i + 1) * dt
        result = thermal.summary(grid, idx)
        result["first_omega_s"] = formed
        result["position_mm"] = gauge.position_mm
        result["dt_s"] = dt
        result["last"] = shares(status, geom)
        if (
            result["heat_error"] > 1e-6
            or result["max_spent"] > 1.0
            or abs(
                result["tissue_j"] + result["unheated_liquid_source_j"] - 20 * seconds
            )
            > 1e-8
        ):
            raise RuntimeError("Invalid energy or hydration ledger")
    return dict(
        n=n,
        shape=shape,
        closure_mm=closure,
        extent=extent,
        fat_s_m=fat_s_m,
        duration_s=seconds,
        initial=start,
        pulse=result,
        refreshes=source.evaluations,
        transitions=source.events,
        electrical_error=source.max_error,
    )


def design():
    for n in (3, 6, 12):
        for shape, height in product(("coaxial", "split"), (0.0, 0.88)):
            yield dict(n=n, shape=shape, closure=height, seconds=1.0 if n < 12 else 0.0)
            yield dict(n=n, shape=shape, closure=height, seconds=0.0, extent="local")
    for kind, height in product(("coaxial", "split"), (0.0, 0.88)):
        for fat in (0.025, 0.078):
            yield dict(n=6, shape=kind, closure=height, fat_s_m=fat, seconds=1.0)
    yield dict(n=6, shape="split", closure=0.88, seconds=3.0)


def identity():
    from hashlib import sha256
    from .laminotomy_study import sources

    paths = sources("scripts.research.rf_reference")
    return sha256(
        b"".join(
            n.encode() + b"\0" + sha256(contents).digest()
            for n, contents in sorted(paths.items())
        )
    ).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--subset", type=int, nargs="+")
    args = parser.parse_args()
    jobs = list(design())
    source = identity()
    if args.subset and args.out:
        raise ValueError("Cannot publish partial table")
    args.work.mkdir(parents=True, exist_ok=True)
    access = None
    fixtures = {}
    rows = []
    for i, kw in enumerate(jobs, 1):
        if args.subset and i not in args.subset:
            continue
        path = args.work / f"{i:02d}.json"
        if args.out:
            data = json.loads(path.read_text())
            if data["settings"] != kw or data["source"] != source:
                raise ValueError("Wrong experiment")
            rows.append(data["result"])
            continue
        if path.exists():
            raise FileExistsError(path)
        print("start", i, kw, flush=True)
        start = perf_counter()
        if access is None:
            access = prepare()
        n = min(6, kw["n"])
        if n not in fixtures:
            a = access if n == 3 else refine(access)
            sheet, sites = frozen_geometry(a)
            fixtures[n] = Fixture.make(a.box, a.stock, sheet, sites, 4 / 3)
        z = pulse(fixtures[n], **kw)
        with path.open("x") as log:
            json.dump(dict(settings=kw, source=source, result=z), log, allow_nan=False)
        print(
            "saved",
            i,
            round(z["initial"]["tissue"], 6),
            z["refreshes"],
            None if not z["pulse"] else round(z["pulse"]["sensor_rise_c"], 4),
            round(perf_counter() - start, 2),
            flush=True,
        )
    if args.out:
        report = dict(
            schema="drillbench.rf-bath/1",
            source=source,
            comparison=validate(rows),
            rows=rows,
        )
        with args.out.open("x") as out:
            out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
