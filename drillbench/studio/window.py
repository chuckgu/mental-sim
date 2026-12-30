"""Cold mechanical insert beneath a separately milled, flushed M1 aperture."""

from dataclasses import dataclass, field
import math

import numpy as np

from .blood import Blood
from .blood_optics import PathLength, beer
from .capacity import Inlet
from .cloud import Source
from .current import Boundary, Chamber, FREE, STOCK
from .hydraulics import Supply
from .lamina import RADIUS, TOP
from .ligament import Contact, Insert, chamber
from .particles import Particles
from .pressure_flow import PressureFlow, carrier_interval
from .sweep import DT, Action, Experiment, run_path
from .turbidity import ROI
from .visibility import Aperture
from .wet import route

# Independent fixture, synthetic tool guide and exchange limits in mm, mm/s.
SLACK = 0.03
SPAN = 1.65
MAX_SPEED = 10.0
PARK_Z = 1.5
SHANK = 0.46
PROBE = 0.88
MIN_Z = -6.85


@dataclass(frozen=True, slots=True)
class Access:
    box: Chamber
    stock: np.ndarray
    report: dict
    gap_mm: float = field(init=False)

    def __post_init__(self):
        # Conservative distance from the whole guide rectangle to every
        # occupied column. This bounds continuous sweeps, including corners.
        x, y, _ = self.box.xyz
        if self.stock.shape != self.box.shape or self.stock.dtype != np.bool_:
            raise ValueError("Invalid prepared mask")
        d = np.hypot(
            np.maximum(np.abs(x) - self.box.pitch / 2 - SLACK, 0),
            np.maximum(np.abs(y) - self.box.pitch / 2 - SPAN, 0),
        )
        gap = float(d[:, :, 0][self.stock.any(axis=2)].min())
        if gap < max(PROBE, SHANK):
            raise ValueError("Insufficient through-clearance")
        object.__setattr__(self, "gap_mm", gap)
        self.stock.flags.writeable = False


def prepare():
    """Mill an empty block. Remove the stopped burr before inserting tissue."""
    c = Experiment()
    i = c.passes + 1
    path = [*route(c), (i, "layer", 2, -0.65, 0.75), (i, "sweep", 1, c.width, c.feed)]

    def leave():
        for phase, seconds, v in (
            ("withdraw", 2.0, (0.0, 0.0, 5.0)),
            ("park", 1.0, (-5.0, 0.0, 0.0)),
        ):
            for _ in range(round(seconds / DT)):
                yield phase, Action(v, 0.0)

    box = Chamber()
    trial = run_path(
        c, path, h=box.pitch, dt=DT, capture=False, consume=None, after_stop=leave()
    )
    g = trial.world.grid
    keys = (
        "complete",
        "volume_error_mm3",
        "removed_mm3",
        "work_error_j",
        "through_s",
        "peak_force_n",
        "alarm_s",
        "jump_mm",
        "elapsed_s",
        "passes",
        "pitch_mm",
    )
    report = {k: trial.summary[k] for k in keys}
    tip = trial.samples["tip_mm"][-1] - TOP
    report["exit_mm"] = tip.tolist()
    if (
        not report["complete"]
        or trial.samples["next_rpm"][-1] != 0
        or tip[2] < RADIUS
        or abs(tip[0]) < 3.0
    ):
        raise RuntimeError("Burr has not left the fixture")
    # Retain even partial residual columns. The display isosurface can
    # disappear while a thin sheet is still present.
    solid = g.solid & (g.wear < 1.0 - 1.0e-10)
    return Access(box, solid[box.index_map(g)], report)


def _faces(insert):
    """Close a bridge only while all its material edges still exist."""
    tissue = insert.tissue
    p = tissue.p
    faces = p.faces[2]
    broken = p.seam_pairs[tissue.active[p.seams] == 0]
    if broken.size:
        a = faces
        b = faces[:, [1, 2, 0]]
        ids = np.minimum(a, b) * len(tissue.q) + np.maximum(a, b)
        removed = broken[:, 0] * len(tissue.q) + broken[:, 1]
        faces = faces[~np.isin(ids, removed).any(axis=1)]
    return chamber(tissue.q[faces])


def outline(box, insert):
    """Rasterize the span between the lowest and highest sheet intersections."""
    tri = _faces(insert)
    xy = (tri[:, :, :2] - box.lower[:2]) / box.pitch + 0.5
    lo = np.ceil(xy.min(axis=1) - 1.0e-8).astype(int)
    hi = np.floor(xy.max(axis=1) + 1.0e-8).astype(int)
    if np.any(lo < 1) or np.any(hi >= np.array(box.shape[:2]) - 1):
        raise ValueError("Insert has left the fixture")
    offsets = np.indices((hi - lo + 1).max(axis=0)).reshape(2, -1).T
    p = lo[:, None, :] + offsets[None, :, :]
    u, v = (xy[:, 1:, :] - xy[:, :1, :]).transpose(1, 0, 2)
    d = p - xy[:, :1, :]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    area = cross(u, v)
    valid = np.abs(area) > 1.0e-10
    den = np.where(valid, area, 1.0)[:, None]
    s = cross(d, v[:, None, :]) / den
    t = cross(u[:, None, :], d) / den
    ok = valid[:, None] & (s >= -1.0e-8) & (t >= -1.0e-8) & (s + t <= 1.0 + 1.0e-8)
    z0, z1, z2 = tri[:, :, 2].T[:, :, None]
    z = (z0 + (z1 - z0) * s + (z2 - z0) * t)[ok]
    i, j = p[ok].T
    top = np.full(box.shape[:2], -np.inf)
    bottom = np.full(box.shape[:2], np.inf)
    np.maximum.at(top, (i, j), z)
    np.minimum.at(bottom, (i, j), z)
    height = box.xyz[2]
    return (height <= top[:, :, None]) & (height >= bottom[:, :, None])


def tool_mask(box, contact):
    x, y, z = box.xyz
    a, b, c = contact.tip_mm
    r2 = (x - a) ** 2 + (y - b) ** 2
    radius = contact.radius_mm
    return ((z >= c + radius) & (r2 < SHANK**2)) | (r2 + (z - c) ** 2 <= radius**2)


def check_position(contact):
    x, y, z = contact.tip_mm
    if abs(x) > SLACK or abs(y) > SPAN or not MIN_Z <= z <= PARK_Z:
        raise ValueError("Position outside the instrument guide")


class Vents:
    """Two supply-side ports on the exposed upward ligament surface."""

    def __init__(self, water, insert):
        self.inlet = Inlet(water)
        self.insert = insert
        self.cells = [None, None]
        self.largest_offset = 0.0

    def tag(self, f):
        if not np.any(self.insert.cut):
            return
        self.inlet.refresh()
        kind = self.inlet.kind.numpy()
        # Choose upward wet faces of the insert only. Exclude covered sites,
        # bone and isolated water. Equal distances use lexicographic order.
        mask = self.sheet[:, :, :-1] & ~self.instrument[:, :, :-1]
        mask &= (kind[:, :, :-1] == STOCK) & (kind[:, :, 1:] == FREE)
        cells = np.argwhere(mask)
        xyz = f.box.lower + (cells - [0.5, 0.5, 0.0]) * f.box.pitch
        self.cells = [None, None]
        for j, point in enumerate(self.insert.sites):
            if not self.insert.cut[j] or not len(cells):
                continue
            dist = np.linalg.norm(xyz - point, axis=1)
            i = int(dist.argmin())
            if dist[i] <= 0.55:
                self.cells[j] = tuple(map(int, cells[i]))
                self.largest_offset = max(self.largest_offset, float(dist[i]))
        wet = [c is not None for c in self.cells]
        self.insert.expose(wet)
        if any(wet):
            codes = f.ports.numpy().copy()
            counts = f.tally.numpy().copy()
            for k, c in enumerate(self.cells, 5):
                if c is not None:
                    if codes[c][2] != 0:
                        raise RuntimeError("Overlapping hydraulic boundaries")
                    codes[c][2] = -k
                    counts[k] += 1
            f.ports.assign(codes)
            f.tally.assign(counts)


def clear_camera(blood):
    """No drilling emissions survive the independent fixture setup."""
    empty = np.empty(0)
    loc = np.empty((0, 3))
    source = Source(empty, loc, loc, empty, empty, empty, empty)
    return PathLength(blood, Aperture(Particles(blood.water, source)))


class ChamberInsert:
    """One-way contact geometry to fluid, back pressure to the two open ends."""

    insert_type = Insert
    carrier_type = Blood
    stop_at_air = False

    def __init__(
        self, access, *, initial=Contact((0.0, -SPAN, PARK_Z), "sham"), device=None
    ):
        from .cannula import PORTAL

        check_position(initial)
        self.current = initial
        self.insert = self.insert_type()
        self.access = access
        self.water = f = PressureFlow(access.box, device=device)
        self.dt = carrier_interval(f.box)
        self.vents = Vents(f, self.insert)
        self.pose = Boundary((0.0, 0.0, 18.0), mouth=PORTAL, irrigation=0.0)
        self.step_count = 0
        self.last_interval = self.dt
        self.flux = np.zeros(6)
        self.requested = np.zeros(2)
        self.unavailable_s = np.zeros(2)
        self.max_flux_error = 0.0
        self.refresh()
        self.blood = self.carrier_type(f)
        self.camera = clear_camera(self.blood)

    def refresh(self):
        v = self.vents
        a = self.access
        v.sheet = outline(a.box, self.insert)
        v.instrument = tool_mask(a.box, self.current)
        if np.any(v.instrument & a.stock) or np.any(v.sheet & a.stock):
            raise RuntimeError("Intersecting window geometry")
        stock = self.occupied(a.stock | v.sheet | v.instrument)
        self.water.geometry(stock, self.pose, sources=v)

    def occupied(self, stock):
        return stock

    def move(self, contact, feed=Supply()):
        if self.water.air:
            raise ValueError("Terminated on air ingress")
        check_position(contact)
        a = self.current
        if a.mode != contact.mode and min(a.tip_mm[2], contact.tip_mm[2]) < PARK_Z:
            raise ValueError("Remove the instrument before exchanging tips")
        if math.dist(a.tip_mm, contact.tip_mm) > self.dt * MAX_SPEED + 1.0e-9:
            raise ValueError("Instrument velocity exceeds limit")
        before = self.insert.released_paths
        self.insert.step(contact, self.dt)
        self.current = contact
        self.step_count += 1
        if (
            self.step_count % 4 == 0
            or a.mode != contact.mode
            or self.insert.released_paths != before
        ):
            self.refresh()
        f = self.water
        flow = f.drive(feed, self.insert.outlets(), dt=self.dt)
        if flow.air and not self.stop_at_air:
            raise RuntimeError("Air ingress in cold fixture")
        self.last_interval = dt = flow.dt_s
        if dt == 0.0:
            return flow
        self.blood.advance(dt)
        self.flux += f.outward * (dt / 60.0)
        self.requested += np.array([flow.wall, flow.vein]) * (dt / 60.0)
        self.unavailable_s += dt * (self.insert.cut & (f.areas[5:] == 0))
        self.max_flux_error = max(self.max_flux_error, f.flux_error)
        return flow

    def report(self):
        q = self.blood.report()
        w = self.insert.tissue
        rate = np.array([q.wall_ml, q.vein_ml])
        drift = np.max(
            np.abs(rate - self.requested) / np.maximum(self.requested, 1.0e-15)
        )
        water = abs(self.flux.sum()) / max(1.0e-15, np.abs(self.flux).max())
        if (
            max(
                w.circuit.balance,
                water,
                drift,
                self.max_flux_error,
                q.relative,
                q.volume_error,
            )
            > 1.0e-6
            or w.circuit.issued
            or w.net_heat
            or self.water.check().wall_leak
        ):
            raise RuntimeError("Inconsistent insert balance")
        return dict(
            time_s=(
                self.step_count * self.dt
                if not self.water.air
                else (self.step_count - 1) * self.dt + self.last_interval
            ),
            gaps=self.insert.released_paths,
            occluded_s=self.unavailable_s.tolist(),
            network_balance=float(w.circuit.balance),
            legacy_issued=w.circuit.issued,
            first_cut_s=w.cut_at,
            max_root_motion_mm=w.max_root,
            opening_mm=float(w.opening().max()),
            offset_mm=self.vents.largest_offset,
            water_error=float(max(self.max_flux_error, water)),
            blood_error=q.relative,
            volume_error=q.volume_error,
            supply_error=float(drift),
            pressure_mmhg=self.water.pressure,
            blood_ml=q.released_ml,
            left_ml=q.wall_ml,
            right_ml=q.vein_ml,
            liquid_ml=q.liquid_ml,
            storage_ml=q.storage_ml,
            suction_ml=q.aspirated_ml,
            portal_ml=q.portal_ml,
            reverse_ml=q.reverse_ml,
            rgb=tuple(map(float, beer(self.camera.read()[ROI]).mean(axis=0))),
        )
