"""Three.js and Warp observations from one immutable M1 trial."""

from collections import OrderedDict
from functools import partial
from threading import Lock
import math
import cv2 as cv
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.spatial.transform import Rotation

from ..atlas.publish import encode
from ..atlas.serve import jpeg
from ..scope.optics import project, FOCAL, SIZE, APERTURE
from ..scope.sim import develop
from ..spine.anatomy import mesh
from ..spine.export import b64
from ..transfer.scene import combine, part
from .core import integer, check
from .burr import fluted, STILL_RPM
from .facies import dress, lattice
from .lamina import PRESETS
from .endoscope import Lens
from .rig import instruments, shaft_radius
from .sweep import archive, simulate

# Indexed by cut.Layer. This code never reads a CT or a patient image.
TAGS = np.array([25, 26, 23], "i")
COLORS = np.array([[150, 72, 62], [199, 148, 130], [233, 225, 211]], "f")
SIGNALS = (
    "time_s",
    "load_n",
    "alarm_n",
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


def shaded(g, f, bone, deposit=None):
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
    if deposit is not None:
        rgb += deposit[:, None] * (np.array([246.0, 235.0, 213.0]) / 255.0 - rgb)
    # Ambient occlusion from neighbouring occupied volume, display only.
    density = gaussian_filter(f.field, 0.85 / g.h)
    blocked = map_coordinates(density, u.T, order=1, mode="nearest")
    shade = np.rint(np.clip(1.45 - 1.28 * blocked, 0.30, 1.0) * 255)
    outputs = encode(bone, shade)
    for item in outputs:
        ids = np.unique(faces[tags == item["tag"]])
        item["pigment"] = b64(np.rint(255 * rgb[ids] ** 2.2), "u1")
        if deposit is not None:
            item["cover"] = b64(np.rint(255 * deposit[ids]), "u1")
    return outputs


def section(g, f, tip, radius, *, plane_y=None, mouth=None):
    x, y, z = g.axes
    if plane_y is None:
        plane_y = tip[1]
    u = float(np.clip((plane_y - y[0]) / g.h, 0, len(y) - 1))
    j = min(int(u), len(y) - 2)
    weight = u - j
    field = (1 - weight) * f.field[:, j, :] + weight * f.field[:, j + 1, :]
    tags = g.layers[:, j, :]
    grey, tint = np.array([70.0, 140.0, 225.0])[tags], COLORS[tags]
    if g.mineral is not None:
        # A scan sees how much bone a cell holds, so the struts show up in it.
        held = (1 - weight) * g.mineral[:, j, :] + weight * g.mineral[:, j + 1, :]
        part_of = np.clip(held / g.mill.composition.cortex, 0.0, 1.0)
        grey = 38.0 + 187.0 * part_of
        tint = COLORS[0] + part_of[..., None] * (COLORS[2] - COLORS[0])
    intensity = np.rint(field * grey).T.copy()
    # The image and the WebGL cut plane share this XZ field.
    ct = dict(
        width=len(x),
        height=len(z),
        origin_mm=[float(x[0]), float(z[0])],
        step_mm=g.h,
        pixels=b64(intensity, "u1"),
    )
    bg = np.array([15, 17, 22], "f")
    rgb = bg + field[..., None] * (tint - bg)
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
    # After the burr moves aside its full radius must not appear at the
    # tube centre. Draw only the actual intersections of this slice.
    rr = radius**2 - (plane_y - tip[1]) ** 2
    if rr > 0:
        cv.circle(
            view, centre, round(math.sqrt(rr) * scale), (255, 255, 255), 2, cv.LINE_AA
        )
    if mouth is not None:
        from .current import BORE, OUTER

        dy = plane_y - mouth[1]
        if abs(dy) < OUTER:
            z0 = round((z[-1] - mouth[2] + 0.5 * g.h) * scale)
            if z0 >= 0:
                a = math.sqrt(OUTER**2 - dy**2)
                b = math.sqrt(max(0.0, BORE**2 - dy**2))
                x0 = (mouth[0] - x[0] + 0.5 * g.h) * scale
                for side in (-1, 1):
                    i, j = sorted(
                        (round(x0 + side * a * scale), round(x0 + side * b * scale))
                    )
                    cv.rectangle(view, (i, 0), (j, z0), (255, 255, 255), -1)
    return dict(y_mm=float(plane_y), ct=ct), jpeg(view)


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


def render(scope, parts, tip, rpm, t, particles, paint):
    scene = combine(parts)
    rgb, depth, tags = scope.render(
        scene, tip, math.tau * (t * rpm / 60 % 1), min(1.0, rpm / 20000)
    )
    rgb = paint(rgb, tags, scene, scope.device)
    grain_image(rgb, depth, particles)
    return jpeg(develop(rgb))


class Replay:
    def __init__(self, r):
        self.trial = r
        self.frames = OrderedDict()
        mill = r.world.grid.mill
        self.tool = self.still = instruments("drill", mill.radius, 1.0, 37.0)
        burr = None
        if mill.burr == "fluted":
            # The flutes can be seen only while the burr is not turning.
            head = fluted(mill.radius, mill.edges, shaft_radius(mill.radius))
            self.still = [head, *self.tool[1:]]
            burr = encode(head, np.full(len(head[0]), 255))[0]
        s = r.samples
        self.removed = np.cumsum(s["removed_mm3"])
        self.layers = np.cumsum(s["layer_mm3"], axis=0)
        self.mineral = np.r_[0.0, np.cumsum(r.parcels["volume_mm3"])]
        trace = [self.readout(f) for f in r.frames]
        self.overview = dict(
            summary=r.summary,
            trace=trace,
            events=self.events(),
            burr=burr,
            net=lattice(
                r.world.case.lamina,
                *(tuple(float(a[i]) for a in r.world.grid.axes) for i in (0, -1)),
            ),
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
            values.update(factor=1.0, rpm=float(s["rpm"]), alarm_n=float(s["alarm_n"]))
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

    def data(self):
        return archive(self.trial)

    def profile(self, g, f, tip, row):
        return section(g, f, tip, g.mill.radius)

    def painter(self, f, tip, row, dust=None):
        """How bone and burr surfaces of one frame look through the endoscope."""
        world = self.trial.world
        return partial(
            dress,
            tip=tip,
            axis=Rotation.from_quat(f.pose[-1, 3:]).apply([0.0, 0.0, 1.0]),
            radius=world.grid.mill.radius,
            lamina=world.case.lamina,
            turning=row["rpm"] >= STILL_RPM,
            dust=dust,
        )

    def scene(self, f, tip, row):
        """What a `Lens` needs to know about the tool and the bone of one frame."""
        world = self.trial.world
        return dict(
            head=self.still[0],
            tip=tip,
            rot=Rotation.from_quat(f.pose[-1, 3:]).as_matrix(),
            mill=world.grid.mill,
            turning=row["rpm"] >= STILL_RPM,
            lamina=world.case.lamina,
            time_s=row["time_s"],
        )

    def draw(self, i, scope, f, bone, parts, tip, row):
        markers = grains(self.trial, f, tip)
        if isinstance(scope, Lens):
            # The head of the burr comes apart, so that it can turn.
            view = self.scene(f, tip, row)
            seen = jpeg(
                scope.picture([bone, *parts[2:]], chips=markers, **view)[0]
            )
        else:
            seen = render(
                scope,
                parts,
                tip,
                row["rpm"],
                row["time_s"],
                markers,
                self.painter(f, tip, row),
            )
        return dict(
            geo=shaded(self.trial.world.grid, f, bone),
            scope=seen,
            grains=markers.tolist(),
        )

    def frame(self, i, scope):
        check(integer(i, 0, len(self.overview["trace"]) - 1))
        if i in self.frames:
            self.frames.move_to_end(i)
            return self.frames[i]
        r = self.trial
        g = r.world.grid
        f = r.frames[min(i, len(r.frames) - 1)]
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
            rpm=row["rpm"],
        )
        bone = surface(g, f)
        fields, profile = self.profile(g, f, tip, row)
        rot = Rotation.from_quat(f.pose[-1, 3:]).as_matrix()
        tool = self.still if row["rpm"] < STILL_RPM else self.tool
        parts = [bone] + [
            (v @ rot.T + tip, faces, n @ rot.T, tags) for v, faces, n, tags in tool
        ]

        packet = dict(
            case="lamina",
            milling=True,
            tick=i,
            stats=stats,
            pose=f.pose.tolist(),
            **self.draw(i, scope, f, bone, parts, tip, row),
            device=str(scope.device),
            fields=fields,
            section=profile,
        )
        self.frames[i] = packet
        if len(self.frames) > 32:
            self.frames.popitem(last=False)
        return packet


VACUUM = {"wet-sweep-bleed": -80.0, "wet-sweep-closed": None}
WET = {
    f"wet-{path}-{action}": (path, action)
    for path in ("sweep", "narrow")
    for action in ("none", "beside", "portal", "late", "inside")
}
WET.update({name: ("sweep", name.split("-")[-1]) for name in VACUUM})


class Trials:
    """Bounded process-local cache. Requests select built-in inputs only."""

    def __init__(self):
        self.cache = OrderedDict()
        self.progress = {}
        self.counter_lock = Lock()
        self.tapes = {}
        self.scope = None

    def update(self, name, done, total):
        with self.counter_lock:
            self.progress[name] = dict(done=done, total=total)

    def remember(self, name, replay):
        self.cache[name] = replay
        self.cache.move_to_end(name)
        wet = [key for key in self.cache if key in WET]
        for key in wet[:-3]:
            self.cache.pop(key)
            self.update(key, 0, 0)

    def request(self, d):
        name = d.get("preset")
        op = d["op"]
        check(
            isinstance(name, str)
            and (name in PRESETS or name in WET)
            and op in ("mill", "mill-frame", "mill-data", "mill-progress")
        )
        check(
            set(d)
            == ({"op", "preset", "tick"} if op == "mill-frame" else {"op", "preset"})
        )
        if op == "mill-progress":
            check(name in WET)
            with self.counter_lock:
                return self.progress.get(name, dict(done=0, total=0)).copy()
        if name not in self.cache:
            check(op == "mill")
            if name in WET:
                from .wet import irrigate
                from .wet_replay import WetReplay
                from .lavage import evaluate, controller

                path, action = WET[name]
                new = path not in self.tapes
                if new:
                    self.tapes[path] = irrigate(PRESETS[path])
                self.update(name, 0, len(self.tapes[path].trial.frames))
                try:

                    def progress(done, total):
                        self.update(name, done, total)

                    if name in VACUUM:
                        from .bleed import hydrate, reference
                        from .bleed_replay import BleedReplay

                        choose = reference(path, vacuum=VACUUM[name])
                        run = hydrate(
                            self.tapes[path], choose, capture=True, progress=progress
                        )
                        replay = BleedReplay(run, action, reused=not new)
                    else:
                        run = evaluate(
                            self.tapes[path],
                            controller(action),
                            capture=True,
                            progress=progress,
                        )
                        replay = WetReplay(run, action, reused=not new)
                    self.remember(name, replay)
                except Exception:
                    self.update(name, 0, 0)
                    raise
            else:
                self.remember(name, Replay(simulate(PRESETS[name])))
        self.cache.move_to_end(name)
        replay = self.cache[name]
        if op == "mill":
            return replay.overview
        if op == "mill-data":
            return replay.data()
        check(integer(d["tick"], 0, len(replay.overview["trace"]) - 1))
        if self.scope is None:
            self.scope = Lens()
        return replay.frame(d["tick"], self.scope)
