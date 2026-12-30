"""One wet sample drives the existing Studio mesh, Warp image and inspector."""

from functools import lru_cache
import math

import cv2 as cv
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import trimesh

from ..atlas.publish import encode
from ..atlas.serve import jpeg
from ..scope.optics import APERTURE, SIZE, project
from ..scope.sim import develop
from ..transfer.scene import combine, part
from .cloud import SUSPENDED, DEPOSITED, MINERAL
from .current import BORE, OUTER
from .facies import powder
from .lamina import TOP
from .endoscope import Lens
from .mill_replay import Replay, shaded, section
from .sweep import archive
from .veil import underwater, volume

CANNULA = 94


@lru_cache(maxsize=1)
def _tube():
    tube = trimesh.creation.annulus(r_min=BORE, r_max=OUTER, height=34.0, sections=48)
    tube.apply_translation((0.0, 0.0, 17.0))
    return part(tube.vertices, tube.faces, CANNULA)


def cannula(xyz):
    # Show the true position, including travel between policy targets.
    # The flow boundary itself is rasterized to the nearest liquid face.
    point = np.array(xyz, float)
    v, f, n, tags = _tube()
    return v + TOP + point, f, n, tags


def settlement(source, snap, bone):
    """Render only deposits near a stock face. Never modify the physics mesh."""
    v, faces, normal, tags = bone
    weight = np.zeros(len(v))
    use = (snap.status == DEPOSITED) & (source.phase[snap.ids] == MINERAL)
    if not np.any(use):
        return bone, weight
    points = snap.xyz[use] + TOP
    volume = source.volume_mm3[snap.ids[use]]
    # Share volume and cross section across nearby vertices. This local
    # relief of the mesh is for display only. Scoring uses Aperture rays.
    dist, idx = cKDTree(v).query(points, k=6, distance_upper_bound=0.54)
    kernel = np.exp(-0.5 * (dist / 0.19) ** 2)
    kernel *= volume[:, None] / np.maximum(kernel.sum(axis=1, keepdims=True), 1.0e-12)
    cross = kernel * (1.5 / source.diameter_mm[snap.ids[use], None])
    projected = np.bincount(idx.ravel(), weights=cross.ravel(), minlength=len(v))[
        : len(v)
    ]
    stored = np.bincount(idx.ravel(), weights=kernel.ravel(), minlength=len(v))[
        : len(v)
    ]
    a, b, c = (v[faces[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6.0
    dual = np.bincount(faces.ravel(), weights=np.repeat(area, 3), minlength=len(v))
    depth = stored / np.maximum(dual, 1.0e-6)
    cover = -np.expm1(-projected / np.maximum(dual, 1.0e-6))
    layer = 0.22 * (1.0 - np.exp(-depth / 0.22))
    return part(v + normal * layer[:, None], faces, tags), cover


def markers(source, snap, g, f, tip, mouth=None):
    """Stable subset of actual suspended parcels outside both visible solids."""
    moving = snap.status == SUSPENDED
    ids = snap.ids[moving]
    pts = snap.xyz[moving] + TOP
    if len(ids) == 0:
        return np.empty((0, 5))
    dist = np.linalg.norm(pts - np.asarray(tip), axis=1)
    orig = np.array([axis[0] for axis in g.axes])
    solid = map_coordinates(f.field, ((pts - orig) / g.h).T, order=1, mode="constant")
    d = np.clip(
        np.minimum(
            source.diameter_mm[ids], np.cbrt(6.0 * source.volume_mm3[ids] / np.pi)
        ),
        0.055,
        0.38,
    )
    valid = (
        (dist > g.mill.radius + d * 0.5) & (solid < 0.48) & (pts[:, 2] > TOP[2] - 6.5)
    )
    if mouth is not None:
        relative = pts - TOP - np.array(mouth)
        valid &= (relative[:, 2] < -0.5 * d) | (
            np.linalg.norm(relative[:, :2], axis=1) > OUTER + 0.5 * d
        )
    choose = np.flatnonzero(valid)
    if len(choose) > 420:
        # A stable per-packet priority avoids sampling a new cloud on every frame.
        priority = (ids[choose].astype(np.int64) * 2654435761) % 4294967296
        choose = choose[np.argpartition(priority, 419)[:420]]
    return np.column_stack((pts[choose], d[choose], source.phase[ids[choose]]))


def paths(snap):
    """Show selected real sink crossings from the immediately preceding interval."""
    x = snap.arrivals
    if not len(x):
        return x
    count = min(24, len(x))
    return x[np.linspace(0, len(x) - 1, count, dtype=int)] + TOP


def _visible(points, depth):
    uv, z = project(points)
    xy = np.rint(uv).astype(int)
    x, y = np.clip(xy, 0, SIZE - 1).T
    z0 = depth[y, x]
    return xy, z, (APERTURE[y, x] & (z > 0.0) & ((z0 == 0.0) | (z < z0)))


def submerged(scope, parts, tip, rpm, time_s, source, snap, paint):
    """The lit scene through the water, and the depth of each first surface."""
    scene = combine(parts)
    rgb, depth, tags = scope.render(
        scene,
        tip,
        math.tau * (time_s * rpm / 60 % 1),
        min(1.0, rpm / 20000),
    )
    rgb = paint(rgb, tags, scene, scope.device)
    rgb[tags == CANNULA] *= np.array([0.80, 1.02, 1.12], np.float32)
    return underwater(source, snap, rgb, depth, time_s, scope.device), depth


def scope_image(scope, parts, tip, row, run, snap, lines, paint):
    rgb, depth = submerged(
        scope, parts, tip, row["rpm"], row["time_s"], run.source, snap, paint
    )
    trails(rgb, depth, lines, (0.89, 0.94, 0.93))
    return jpeg(develop(rgb))


def trails(rgb, depth, lines, colour):
    if len(lines):
        xy, _, keep = _visible(lines.reshape(-1, 3), depth)
        xy, keep = xy.reshape(*lines.shape[:2], 2), keep.reshape(lines.shape[:2])
        for path, show in zip(xy, keep):
            for j in np.flatnonzero(show[1:] & show[:-1]):
                if np.any(path[j] != path[j + 1]):
                    cv.line(rgb, tuple(path[j]), tuple(path[j + 1]), colour, 1)


FIELDS = (
    "transmission_pct",
    "aspirated_ml",
    "flow_ml_min",
    "suspended_mm3",
    "deposited_mm3",
    "captured_mm3",
    "exited_mm3",
    "suspended_marrow_mm3",
    "roof_mm3",
    "roof_mineral_mm3",
    "roof_marrow_mm3",
)
SIGHT = ("floor_open", "floor_haze", "floor_cover", "floor_visible")
FLUID = np.dtype(
    [
        ("time_s", "<f8"),
        ("tick", "<i8"),
        ("mouth_mm", "<f8", (3,)),
        ("installed", "?"),
        ("goal_mm", "<f8", (3,)),
        ("has_goal", "?"),
        ("floor_valid", "?"),
        ("q1_valid", "?"),
        ("transmission_q1", "<f8"),
        ("floor_visible_q1", "<f8"),
        ("contacts", "<i8"),
        ("contact_s", "<f8"),
        ("on", "?"),
        ("strength_ml_min", "<f8"),
        ("inlet_ml", "<f8"),
        ("portal_ml", "<f8"),
    ]
    + [(k, "<f8") for k in FIELDS + SIGHT]
    + [(k + "_marrow_mm3", "<f8") for k in ("deposited", "captured", "exited")]
)


class WetReplay(Replay):
    control_field = "strength_ml_min"
    valve_field = "on"

    def __init__(self, run, name, *, reused=False):
        r = run.tape.trial
        super().__init__(r)
        self.run = run
        info = self.overview
        base = info["trace"]
        data = run.summary
        elapsed = data["time_s"]
        wall = r.summary["wall_s"] + data["wall_s"]
        info["summary"] = dict(
            r.summary,
            task=data["task"],
            engine=data["engine"],
            mechanical_engine=r.summary["engine"],
            mechanical_s=r.summary["elapsed_s"],
            mechanical_wall_s=r.summary["wall_s"],
            reused_tape=reused,
            policy=name,
            saline=data,
            elapsed_s=elapsed,
            wall_s=wall,
            wall_per_sim_s=wall / elapsed,
        )
        controls = []
        dtype = np.dtype(FLUID.descr)
        dtype.names = tuple(
            self.control_field if key == "strength_ml_min" else key
            for key in FLUID.names
        )
        self.fluid = np.zeros(len(run.trace), dtype=dtype)
        trace = []
        for i, (row, snap) in enumerate(zip(run.trace, run.frames, strict=True)):
            current = base[min(i, len(base) - 1)].copy()
            if current["step"] != row["tick"]:
                raise ValueError("Misaligned mechanical frame")
            if i >= len(base):
                current["phase"] = "wash"
            a = row["action"]
            on = a[self.valve_field]
            strength = a[self.control_field]
            mouth = row.get("mouth_mm", a["mouth_mm"])
            installed = mouth is not None
            floor = tuple(row.get(k) for k in SIGHT)
            for k, v in zip(SIGHT, floor, strict=True):
                current[k + "_pct"] = 100.0 * v if v is not None else None
            c = row["mineral_mm3"]
            m = row["marrow_mm3"]
            current.update(
                time_s=row["time_s"],
                transmission_pct=100.0 * row["transmission"],
                aspirated_ml=row["water_ml"][2],
                flow_ml_min=row["suction_ml_min"]
                if "suction_ml_min" in row
                else (strength if on else 0.0),
                suspended_mm3=c["suspended"],
                deposited_mm3=c["deposited"],
                captured_mm3=c["aspirated"],
                exited_mm3=c["exited"],
                suspended_marrow_mm3=m["suspended"],
                roof_mm3=row.get("roof_mm3", 0.0),
                roof_mineral_mm3=row.get("roof_mineral_mm3", 0.0),
                roof_marrow_mm3=row.get("roof_marrow_mm3", 0.0),
                mouth_mm=mouth,
                mouth_world_mm=(np.asarray(mouth) + TOP).tolist()
                if installed
                else None,
                goal_mm=a["mouth_mm"],
                contacts=row.get("contacts", 0),
                contact_s=row.get("contact_s", 0.0),
                blocked=row.get("blocked", False),
            )
            self.fluid[i] = (
                row["time_s"],
                row["tick"],
                mouth or (0.0, 0.0, 0.0),
                installed,
                a["mouth_mm"] or (0.0, 0.0, 0.0),
                a["mouth_mm"] is not None,
                floor[-1] is not None,
                "transmission_q1" in row,
                row.get("transmission_q1", 0.0),
                row.get("floor_visible_q1") or 0.0,
                current["contacts"],
                current["contact_s"],
                on,
                strength,
                *row["water_ml"][:2],
                *(current[k] for k in FIELDS),
                *(v if v is not None else 0.0 for v in floor),
                m["deposited"],
                m["aspirated"],
                m["exited"],
            )
            if current["flow_ml_min"] and (not trace or not trace[-1]["flow_ml_min"]):
                controls.append((i, "suction"))
            trace.append(current)
        info["trace"] = trace
        info["fluid"] = {k: self.fluid[k].tolist() for k in ("time_s", *FIELDS)}
        for k in SIGHT:
            info["fluid"][k + "_pct"] = [r[k + "_pct"] for r in trace]
        if run.tape.access:

            def first(condition, event):
                at = next((j for j, r in enumerate(trace) if condition(r)), None)
                if at is not None:
                    controls.append((at, event))

            first(lambda r: r["phase"] == "withdraw", "withdraw")
            first(lambda r: r["phase"] == "park", "park")
            first(lambda r: r["phase"] == "wash", "wash")
            first(
                lambda r: r["mouth_mm"] is not None and r["mouth_mm"][2] < 0.0, "inside"
            )
            first(lambda r: r["contacts"] > 0, "contact")
        else:
            controls.append((len(base) - 1, "wash"))
        if not data["censored"]:
            t = data["recovery_s"] + data["off_s"]
            controls.append(
                (int(np.searchsorted(self.fluid["time_s"], t - 1.0e-8)), "clear")
            )
        for i, what in controls:
            info["events"].append(
                dict(
                    time_s=trace[i]["time_s"],
                    frame=i,
                    kind=what,
                    load_n=trace[i]["load_n"],
                    pass_no=trace[i]["pass_no"],
                )
            )
        info["events"].sort(key=lambda q: q["time_s"])

    def data(self):
        return archive(self.trial, summary=self.overview["summary"], fluid=self.fluid)

    def profile(self, g, f, tip, row):
        p = row["mouth_mm"]
        mouth = np.array(p) + TOP if p is not None else None
        y = None
        if row["phase"] in ("park", "wash"):
            # Follow a tube seated in the groove. When both tools are
            # parked inspect the groove centre instead of an intact side.
            y = mouth[1] if p is not None and p[2] <= 0.8 else TOP[1]
        return section(g, f, tip, g.mill.radius, plane_y=y, mouth=mouth)

    def draw(self, i, scope, f, bone, parts, tip, row):
        g = self.trial.world.grid
        src = self.run.source
        snap = self.run.frames[i]
        layer, coverage = settlement(src, snap, bone)
        opaque = shaded(g, f, layer, coverage)
        parts[0] = layer
        if row["mouth_mm"] is not None:
            mouth = cannula(row["mouth_mm"])
            parts.append(mouth)
            opaque.extend(encode(mouth, np.full(len(mouth[0]), 255)))
        grains = markers(src, snap, g, f, tip, row["mouth_mm"])
        lines = paths(snap)
        dust = powder(src, snap, scope.device)
        if isinstance(scope, Lens):
            view = self.scene(f, tip, row)
            rgb, depth = scope.picture(
                [layer, *parts[2:]], water=(src, snap), dust=dust, **view
            )
            over = rgb.copy()
            trails(over, depth, lines, (226, 236, 233))
            seen = jpeg(cv.addWeighted(over, 0.45, rgb, 0.55, 0.0))
        else:
            paint = self.painter(f, tip, row, dust)
            seen = scope_image(scope, parts, tip, row, self.run, snap, lines, paint)
        return dict(
            geo=opaque,
            scope=seen,
            grains=grains.round(4).tolist(),
            trails=np.round(lines, 4).tolist(),
            cloud=volume(src, snap, scope.device),
            wet=True,
            mouth=row["mouth_world_mm"],
            sediment_vertices=int(np.count_nonzero(coverage > 0.01)),
        )
