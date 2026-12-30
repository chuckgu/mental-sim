"""Three.js and Warp observations from one immutable M1 trial."""

from collections import OrderedDict
import math
import cv2 as cv
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.spatial.transform import Rotation

from ..atlas.publish import encode
from ..atlas.serve import jpeg
from ..scope.optics import Scope, project, FOCAL, SIZE, APERTURE
from ..scope.sim import develop
from ..spine.anatomy import mesh
from ..spine.export import b64
from ..transfer.scene import combine, part
from .core import integer, check
from .lamina import Experiment
from .rig import instruments
from .sweep import archive, simulate

PRESETS = {
    "sweep": Experiment(),
    "narrow": Experiment(width=0.0),
    "forced": Experiment(feed=7.0, rpm=20000.0, power=60.0, increment=1.0),
    "locked": Experiment(rpm=0.0, feed=7.0, increment=1.0),
}
# Indexed by cut.Layer. This code never reads a CT or a patient image.
TAGS = np.array([25, 26, 23], "i")
COLORS = np.array([[169, 95, 59], [203, 150, 98], [237, 216, 185]], "f")
SIGNALS = (
    "time_s",
    "load_n",
    "torque_nm",
    "power_w",
    "local_bite_um",
    "rpm",
    "feed_mm_s",
    "factor",
)


def surface(g, f):
    v, faces = mesh(f.field, g.axes)
    centre = v[faces, 2].mean(axis=1)
    z = np.clip(
        np.rint((centre - g.axes[2][0]) / g.h).astype(int), 0, len(g.axes[2]) - 1
    )
    return part(v, faces, TAGS[g.layers[0, 0, z]])


def shaded(g, f, bone):
    """Interpolate layer colours at shared vertices, even at material seams."""
    v, faces, _, tags = bone
    u = (v - np.array([a[0] for a in g.axes])) / g.h
    layers = g.layers[0, 0]
    rgb = (
        np.column_stack(
            [
                np.interp(u[:, 2], np.arange(len(layers)), channel[layers])
                for channel in COLORS.T
            ]
        )
        / 255
    )
    # Ambient occlusion from neighbouring occupied volume, display only.
    density = gaussian_filter(f.field, 0.85 / g.h)
    blocked = map_coordinates(density, u.T, order=1, mode="nearest")
    shade = np.rint(np.clip(1.45 - 1.28 * blocked, 0.30, 1.0) * 255)
    outputs = encode(bone, shade)
    for item in outputs:
        ids = np.unique(faces[tags == item["tag"]])
        item["pigment"] = b64(np.rint(255 * rgb[ids] ** 2.2), "u1")
    return outputs


def section(g, f, tip, radius):
    x, y, z = g.axes
    u = float(np.clip((tip[1] - y[0]) / g.h, 0, len(y) - 1))
    j = min(int(u), len(y) - 2)
    weight = u - j
    field = (1 - weight) * f.field[:, j, :] + weight * f.field[:, j + 1, :]
    tags = g.layers[:, j, :]
    intensity = np.rint(field * np.array([70, 140, 225])[tags]).T.copy()
    # A true cross-section of the field under the ball centre, in the XZ plane.
    ct = dict(
        width=len(x),
        height=len(z),
        origin_mm=[float(x[0]), float(z[0])],
        step_mm=g.h,
        pixels=b64(intensity, "u1"),
    )
    bg = np.array([19, 30, 42], "f")
    rgb = bg + field[..., None] * (COLORS[tags] - bg)
    w = 480
    h = round(w * len(z) / len(x))
    view = cv.resize(
        rgb.transpose(1, 0, 2)[::-1], (w, h), interpolation=cv.INTER_LINEAR
    ).astype("u1")
    scale = w / (len(x) * g.h)
    centre = (
        round((tip[0] - x[0] + 0.5 * g.h) * scale),
        round((z[-1] - tip[2] + 0.5 * g.h) * scale),
    )
    cv.circle(view, centre, round(radius * scale), (125, 225, 241), 2, cv.LINE_AA)
    return dict(y_mm=float(tip[1]), ct=ct), jpeg(view)


def flight(p, v, t):
    x = p + v * t[:, None]
    x[:, 2] -= 4905.0 * t**2
    return x


def stop_at_bone(field, origin, h, p, v, age):
    """Conservative advancement in the *current* trilinear field.

    Each component of the gradient of an interpolated fraction is bounded by
    1/h. The distance until the 0.5 isosurface is thus at least
    (0.5 - value) h / sqrt(3). An upper bound on speed includes gravity.
    Even an exhausted iteration budget leaves a point on the near side.
    """
    bound = np.maximum(1e-9, np.linalg.norm(v, axis=1) + 9810.0 * age)
    t = np.zeros(len(age))
    valid = np.ones(len(age), bool)
    active = np.arange(len(age))
    factor = h / math.sqrt(3.0)
    for step in range(256):
        if not len(active):
            break
        x = flight(p[active], v[active], t[active])
        rho = map_coordinates(
            field,
            ((x - origin) / h).T,
            order=1,
            mode="constant",
            cval=0.0,
            output=np.float64,
        )
        if step == 0:
            valid &= rho < 0.5
        advance = factor * (0.5 - 1.0e-6 - rho)
        moving = advance > 1.0e-7
        active = active[moving]
        t[active] = np.minimum(age[active], t[active] + advance[moving] / bound[active])
        active = active[t[active] < age[active]]
    return t, valid


def marker_paths(r, f, tip):
    """Very short free-flight markers, without feeding positions back into physics."""
    empty = (np.empty((0, 4)), r.parcels[:0], np.empty(0))
    if not f.tick:
        return empty
    s = r.samples[: f.tick]
    t = s["time_s"][-1]
    first = np.searchsorted(s["time_s"], t - 0.020)
    a = s["parcel_end"][first - 1] if first else 0
    b = s["parcel_end"][-1]
    if a == b:
        return empty
    p = r.parcels[a:b]
    ages = np.repeat(
        t - s["time_s"][first:], np.diff(np.r_[a, s["parcel_end"][first:]])
    )
    g = r.world.grid
    time, valid = stop_at_bone(
        f.field,
        np.array([ax[0] for ax in g.axes]),
        g.h,
        p["position_mm"],
        p["velocity_mm_s"],
        ages,
    )
    x = flight(p["position_mm"], p["velocity_mm_s"], time)
    # A parcel may stand for a fraction of a grain. Bound its marker by
    # the equivalent volume and use a small display-only visibility floor.
    diameter = np.maximum(
        0.11, np.minimum(p["diameter_mm"], np.cbrt(6 * p["volume_mm3"] / math.pi))
    )
    valid &= np.linalg.norm(x - tip, axis=1) + 0.5 * diameter >= g.mill.radius
    return np.column_stack((x[valid], diameter[valid])), p[valid], time[valid]


def grains(r, f, tip):
    return marker_paths(r, f, tip)[0]


def grain_image(rgb, depth, particles):
    if not len(particles):
        return
    uv, d = project(particles[:, :3])
    centres = np.rint(uv).astype(int)
    indices = np.where((centres >= 0).all(1) & (centres < SIZE).all(1) & (d > 0.0))[0]
    for i in indices:
        x, y = centres[i]
        if APERTURE[y, x] and (depth[y, x] == 0 or d[i] < depth[y, x]):
            radius = max(1, round(FOCAL * particles[i, 3] / (2 * d[i])))
            cv.circle(rgb, (int(x), int(y)), radius, (1.0, 0.94, 0.82), -1)


def render(scope, parts, tip, rpm, t, particles):
    rgb, depth, tags = scope.render(
        combine(parts), tip, math.tau * (t * rpm / 60 % 1), min(1.0, rpm / 20000)
    )
    rgb[tags == 26] *= np.array([0.95, 0.88, 0.80], "f")
    grain_image(rgb, depth, particles)
    return jpeg(develop(rgb))


class Replay:
    def __init__(self, r):
        self.trial = r
        self.frames = OrderedDict()
        self.tool = instruments("drill", r.world.grid.mill.radius, 1.0, 37.0)
        s = r.samples
        self.removed = np.cumsum(s["removed_mm3"])
        self.layers = np.cumsum(s["layer_mm3"], axis=0)
        self.mineral = np.r_[0.0, np.cumsum(r.parcels["volume_mm3"])]
        trace = [self.readout(f) for f in r.frames]
        self.overview = dict(
            summary=r.summary,
            trace=trace,
            events=self.events(),
            signals={
                **{k: s[k].tolist() for k in SIGNALS},
                "removed_mm3": self.removed.tolist(),
            },
        )

    def readout(self, f):
        i = f.tick - 1
        s = self.trial.samples[max(i, 0)]
        values = {k: float(s[k]) if i >= 0 else 0.0 for k in SIGNALS}
        if not f.tick:
            wrist = f.pose[-1]
            tip = wrist[:3] + Rotation.from_quat(wrist[3:]).apply([0.0, 0.0, 215.0])
            values.update(factor=1.0, rpm=float(s["rpm"]))
        else:
            tip = s["tip_mm"]
        return dict(
            **values,
            tip_mm=tip.tolist(),
            pass_no=int(s["pass_no"]),
            phase=str(s["phase"]),
            alarm=bool(s["alarm"]) and i >= 0,
            stalled=bool(s["stalled"]) and i >= 0,
            removed_mm3=float(self.removed[i]) if i >= 0 else 0.0,
            layers_mm3=self.layers[i].tolist() if i >= 0 else [0.0, 0.0, 0.0],
            mineral_mm3=float(self.mineral[s["parcel_end"]]) if i >= 0 else 0.0,
            parcels=int(s["parcel_end"]) if i >= 0 else 0,
            chip_um=float(s["chip_um"]) if i >= 0 else 0.0,
            joints_deg=np.rad2deg(f.joints).tolist(),
            step=f.tick,
        )

    def events(self):
        r = self.trial
        times = np.array([f.tick for f in r.frames])
        s = r.samples
        events = []

        def add(i, name):
            row = s[i]
            events.append(
                dict(
                    time_s=float(row["time_s"]),
                    frame=int(np.searchsorted(times, i + 1)),
                    kind=name,
                    load_n=float(row["load_n"]),
                    pass_no=int(row["pass_no"]),
                )
            )

        for i in np.flatnonzero(np.diff(s["pass_no"])) + 1:
            add(i, "layer")
        for mask, name in [
            (s["removed_mm3"] > 0, "cut"),
            (s["alarm"], "alarm"),
            (s["factor"] < 1, "slow"),
            (s["stalled"], "stall"),
            (s["fracture"], "break"),
            (s["through"], "through"),
            (s["set_rpm"] == 0, "off"),
        ]:
            if mask.any():
                add(np.argmax(mask), name)
        add(np.argmax(s["load_n"]), "peak")
        if r.world.through:
            add(np.searchsorted(s["time_s"], r.world.through["jump_s"]), "jump")
        return sorted(events, key=lambda e: e["time_s"])

    def frame(self, i, scope):
        check(integer(i, 0, len(self.trial.frames) - 1))
        if i in self.frames:
            self.frames.move_to_end(i)
            return self.frames[i]
        r = self.trial
        g = r.world.grid
        f = r.frames[i]
        row = self.overview["trace"][i]
        tip = np.array(row["tip_mm"])
        ball = g.mill.radius
        stats = dict(
            x=tip[0],
            y=tip[1],
            z=tip[2],
            tool="drill",
            tool_radius=ball,
            tool_aspect=1.0,
        )
        bone = surface(g, f)
        fields, profile = section(g, f, tip, ball)
        rot = Rotation.from_quat(f.pose[-1, 3:]).as_matrix()
        parts = [bone] + [
            (v @ rot.T + tip, faces, n @ rot.T, tags) for v, faces, n, tags in self.tool
        ]
        markers = grains(r, f, tip)
        image = render(scope, parts, tip, row["rpm"], row["time_s"], markers)
        packet = dict(
            case="lamina",
            milling=True,
            tick=i,
            stats=stats,
            pose=f.pose.tolist(),
            geo=shaded(g, f, bone),
            device=str(scope.device),
            fields=fields,
            section=profile,
            scope=image,
            grains=markers.tolist(),
        )
        self.frames[i] = packet
        if len(self.frames) > 32:
            self.frames.popitem(last=False)
        return packet


class Trials:
    """Bounded process-local cache. Requests select built-in inputs only."""

    def __init__(self):
        self.cache = {}
        self.scope = None

    def request(self, d):
        name = d.get("preset")
        op = d["op"]
        check(
            isinstance(name, str)
            and name in PRESETS
            and op in ("mill", "mill-frame", "mill-data")
        )
        check(
            set(d)
            == ({"op", "preset", "tick"} if op == "mill-frame" else {"op", "preset"})
        )
        if name not in self.cache:
            check(op == "mill")
            self.cache[name] = Replay(simulate(PRESETS[name]))
        replay = self.cache[name]
        if op == "mill":
            return replay.overview
        if op == "mill-data":
            return archive(replay.trial)
        check(integer(d["tick"], 0, len(replay.trial.frames) - 1))
        if self.scope is None:
            self.scope = Scope(material=False)
        return replay.frame(d["tick"], self.scope)
