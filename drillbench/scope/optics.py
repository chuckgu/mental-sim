"""First-hit, fixed endoscope with view-dependent metal, specular wet surfaces and lens falloff."""

import hashlib

import cv2 as cv
import numpy as np

from ..engine import wp
from ..transfer.camera import mottling
from ..transfer.export import write_json
from .material import CACHE, CAM, PLATE, ROOT

SIZE = 720
FOCAL = CAM.focal * SIZE / 480
K = 0.065
Y, X = np.ogrid[:SIZE, :SIZE]
R2 = (((X - (SIZE - 1) / 2) ** 2 + (Y - (SIZE - 1) / 2) ** 2) / (SIZE * 0.5) ** 2).astype("f")
APERTURE = R2 < 0.975**2


def project(points):
    q = (points - CAM.origin) @ CAM.axes.T
    z = q[:, 2]
    uv = q[:, :2] * FOCAL / np.maximum(1.0, z[:, None])
    r2 = (uv**2).sum(1) / (SIZE * 0.5) ** 2
    m = np.ones_like(z)
    for i in range(5):
        m = 1.0 / (1.0 + K * r2 * m * m)
    return uv * m[:, None] + (SIZE - 1) * 0.5, z


def make_reference(mode="depth"):
    movie = CACHE / "cosmos" / ("uncut_" + mode) / "vision.mp4"
    source = cv.VideoCapture(str(movie))
    ok, ref = source.read()
    source.release()
    if not ok:
        raise FileNotFoundError(movie)
    with np.load(PLATE / "base.npz") as d:
        z = d["depth"].astype("f") * 0.005
        label = d["label"]
    # One fixed view. Extract local contrast and bounded low-frequency albedo variations.
    # Erode material boundaries so this texture cannot define the tool or rim.
    valid = cv.erode((label == 23).astype("u1"), np.ones((13, 13), "u1"))
    gray = cv.cvtColor(ref, cv.COLOR_BGR2GRAY).astype("f")
    detail = gray - cv.GaussianBlur(gray, (0, 0), 6.0)
    detail = np.clip(detail * 2.0, -21, 21) / 255 * valid
    # Do not project an uncut surface through the tool or onto a moving layer.
    # Keep small colour variations around a broad per-region median.
    tint = cv.GaussianBlur(ref[:, :, ::-1].astype("f"), (0, 0), 4.8)
    chroma = tint - tint.mean(axis=2, keepdims=True)
    chroma -= np.median(chroma[label == 23], axis=0)
    shading = (tint.mean(axis=2) - cv.GaussianBlur(gray, (0, 0), 34.0)) * 0.72
    tone = np.clip(shading[:, :, None] + 1.05 * chroma, -26.0, 26.0) / 255.0
    tone *= valid[:, :, None] * cv.GaussianBlur(valid.astype("f"), (0, 0), 3.0)[:, :, None]
    x, y = np.meshgrid(np.arange(SIZE, dtype="f"), np.arange(SIZE, dtype="f"))
    x = (x - (SIZE - 1) * 0.5) * (1.0 + K * R2) * 480 / SIZE + 415.5
    y = (y - (SIZE - 1) * 0.5) * (1.0 + K * R2) * 480 / SIZE + 239.5

    def remap(a):
        return cv.remap(a, x, y, cv.INTER_LINEAR)

    ROOT.mkdir(exist_ok=True, parents=True)
    cv.imwrite(str(ROOT / "uncut.png"), ref)
    np.savez_compressed(ROOT / "material.npz", luma=remap(detail), z=remap(z), tone=remap(tone))
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            PLATE / ("uncut_" + mode + ".mp4"),
            PLATE / "text.json",
            movie,
            ROOT / "material.npz",
        ]
    }
    write_json(
        ROOT / "material.json",
        dict(
            mode=mode,
            frames_used=[0],
            sha256=hashes,
            source="uncut, tool-free synthetic L4. Zero action history.",
            max_luma_delta=21 / 255,
            max_tone_delta=26 / 255,
            mask="original L4 only, eroded border, fixed view and axial depth match within 0.04 mm",
        ),
    )
    print("reference", mode, "std", detail.std(), flush=True)


@wp.func
def metallic(
    n: wp.vec3,
    ray: wp.vec3,
    radial: wp.vec3,
    speed: float,
    phase: float,
    x: wp.vec3,
    y: wp.vec3,
    tag: int,
):
    view = -ray
    axis = wp.dot(n, x)
    edge = wp.abs(axis)
    rings = wp.sin(radial[2] * 183.0) * wp.sin(radial[2] * 81.0)
    grit = mottling(radial * 67.0)
    flicker = mottling(radial * 30.0 + wp.vec3(phase, 0.0, 0.0))
    base = wp.vec3(0.39, 0.39, 0.405)
    illum = (
        0.68 + 0.17 * wp.cos(axis * 9.0) + 0.57 * wp.pow(edge, 6.0) + 0.055 * rings + 0.12 * grit
    )
    if tag == 91:
        # Rotation smears the diamond-like texture. This is a shutter model, not a measured RPM.
        a = wp.atan2(radial[1], radial[0]) + phase
        local = wp.vec3(wp.cos(a), wp.sin(a), radial[2])
        stone = mottling(local * 39.0)
        ridges = wp.sin(13.0 * a + 3.0 * radial[2])
        blur = wp.exp(-4.0 * speed * speed)
        jitter = blur * (0.5 * stone + 0.10 * ridges) + 0.042 * flicker
        n = wp.normalize(n + wp.vec3(jitter, jitter * 0.2, blur * grit * 0.52))
        illum = 0.68 + blur * (0.40 * stone + 0.28 * grit) + 0.09 * flicker
        base = wp.vec3(0.48, 0.466, 0.447)
    reflected = ray - 2.0 * wp.dot(ray, n) * n
    horizon = wp.dot(reflected, y)
    spec = wp.pow(wp.max(0.0, wp.dot(n, view)), 32.0)
    stripe = wp.exp(-125.0 * (axis - 0.34) * (axis - 0.34)) + 0.50 * wp.exp(
        -290.0 * (axis + 0.7) * (axis + 0.7)
    )
    if tag == 91:
        stripe = 0.52 * wp.exp(-30.0 * (horizon - 0.34) * (horizon - 0.34))
    face = wp.clamp(wp.dot(n, view), 0.0, 1.0)
    shine = spec * 1.55 + 0.94 * stripe + 0.22 * wp.pow(1.0 - face, 2.0)
    return (
        base * (illum * (0.42 + 0.58 * face))
        + wp.vec3(1.0, 0.98, 0.94) * shine
        + wp.vec3(0.08, 0.023, 0.01) * wp.max(0.0, horizon)
    )


@wp.kernel
def illuminate(
    mesh: wp.uint64,
    indices: wp.array(dtype=int),
    normals: wp.array(dtype=wp.vec3),
    labels: wp.array(dtype=int),
    org: wp.vec3,
    right: wp.vec3,
    down: wp.vec3,
    front: wp.vec3,
    focal: float,
    tip: wp.vec3,
    phase: float,
    speed: float,
    w: int,
    k: float,
    detail: wp.array(dtype=float),
    base_z: wp.array(dtype=float),
    tone: wp.array(dtype=wp.vec3),
    colors: wp.array(dtype=wp.vec3),
    depth: wp.array(dtype=float),
    tags: wp.array(dtype=int),
):
    i = wp.tid()
    x = float(i % w) + 0.5 - 0.5 * float(w)
    y = float(i // w) + 0.5 - 0.5 * float(w)
    r2 = 4.0 * (x * x + y * y) / float(w * w)
    if r2 >= 1.0:
        return
    d = wp.normalize(front + (right * x + down * y) * ((1.0 + k * r2) / focal))
    hit = wp.mesh_query_ray(mesh, org, d, 140.0)
    if not hit.result:
        return
    p = org + d * hit.t
    z = wp.dot(p - org, front)
    depth[i] = z
    tag = labels[hit.face]
    tags[i] = tag
    q = hit.face * 3
    n = wp.normalize(
        normals[indices[q]] * hit.u
        + normals[indices[q + 1]] * hit.v
        + normals[indices[q + 2]] * (1.0 - hit.u - hit.v)
    )
    if wp.dot(n, d) > 0.0:
        n = -n
    shade = wp.vec3(0.0, 0.0, 0.0)
    if tag >= 91:
        shade = metallic(n, d, p - tip, speed, phase, right, down, tag)
    else:
        # Anchor grain in 3D, independent of camera time and future instrument commands.
        st = p + 0.21 * wp.vec3(mottling(p * 0.66), mottling(p * 0.82), mottling(p * 1.36))
        coarse = mottling(st * 1.32)
        grain = mottling(st * 19.0)
        wet = mottling(p * 4.1)
        pores = mottling(st * 8.0)
        speck = wp.max(0.0, pores - 0.34)
        perturb = wp.vec3(mottling(st * 3.1), wet, mottling(st * 4.7))
        n = wp.normalize(n + 0.088 * perturb)
        tissue = wp.vec3(0.92, 0.80, 0.70)
        strength = 0.19
        if tag == 25:
            tissue = wp.vec3(0.81, 0.56, 0.41) + wp.vec3(0.055, 0.095, 0.083) * coarse
            n = wp.normalize(n + 0.18 * wp.vec3(grain, pores, wet))
            strength = 0.24
            speck *= 2.2
        if tag > 30:
            tissue = wp.vec3(0.685, 0.36, 0.277)
            if tag >= 50:
                tissue = wp.vec3(0.874, 0.625, 0.543)
            if tag >= 61:
                tissue = wp.vec3(0.87, 0.525, 0.356)
            strength = 0.375
        exposure = wp.clamp(600.0 / (z * z), 0.50, 1.32)
        diffuse = float(0.0)
        gloss = float(0.0)
        for j in range(3):
            s = 2.0943951 * float(j) + 0.3
            to_light = org - p + right * (2.6 * wp.cos(s)) + down * (2.6 * wp.sin(s))
            ls = wp.normalize(to_light)
            shadow = wp.mesh_query_ray(mesh, p - 0.018 * d, ls, wp.length(to_light))
            if not shadow.result:
                diffuse += wp.max(0.0, wp.dot(n, ls)) * 0.3333333
                half = wp.normalize(ls - d)
                gloss += wp.pow(wp.max(0.0, wp.dot(half, n)), 96.0) * 0.3333333
        illum = (0.32 + 0.61 * diffuse) * exposure
        shade = tissue * (
            illum * (1.0 + 0.127 * coarse + 0.056 * pores + 0.052 * grain - 0.45 * speck)
        )
        shade += wp.vec3(0.98, 0.98, 1.0) * (gloss * strength * (1.0 + wet * 0.60))
        if tag == 23 and wp.abs(base_z[i] - z) < 0.04:
            shade += wp.vec3(1.0, 1.0, 1.0) * detail[i] + tone[i]
    colors[i] = shade


class Scope:
    def __init__(self, material=True, device=None):
        wp.init()
        self.device = wp.get_device(device or ("cuda" if wp.is_cuda_available() else "cpu"))
        with wp.ScopedDevice(self.device):
            if material:
                with np.load(ROOT / "material.npz") as m:
                    self.ref = [wp.array(m[k].ravel(), dtype=float) for k in ("luma", "z")]
                    self.ref.append(wp.array(m["tone"].reshape(-1, 3), dtype=wp.vec3))
            else:
                self.ref = [wp.zeros(SIZE * SIZE, dtype=float) for i in range(2)] + [
                    wp.zeros(SIZE * SIZE, dtype=wp.vec3)
                ]
            self.c = wp.zeros(SIZE * SIZE, dtype=wp.vec3)
            self.z = wp.zeros(SIZE * SIZE, dtype=float)
            self.tags = wp.zeros(SIZE * SIZE, dtype=int)

    def render(self, buffers, tip, phase, rotor):
        v, f, n, ids = buffers
        with wp.ScopedDevice(self.device):
            points = wp.array(v, dtype=wp.vec3)
            tri = wp.array(f.ravel(), dtype=int)
            mesh = wp.Mesh(points=points, indices=tri)
            for a in [self.c, self.z, self.tags]:
                a.zero_()
            wp.launch(
                illuminate,
                dim=SIZE * SIZE,
                inputs=[
                    mesh.id,
                    tri,
                    wp.array(n, dtype=wp.vec3),
                    wp.array(ids, dtype=int),
                    wp.vec3(*CAM.origin),
                    *(wp.vec3(*x) for x in CAM.axes),
                    float(FOCAL),
                    wp.vec3(*tip),
                    float(phase),
                    float(rotor),
                    SIZE,
                    K,
                    *self.ref,
                    self.c,
                    self.z,
                    self.tags,
                ],
            )
            return (
                self.c.numpy().reshape(SIZE, SIZE, 3).copy(),
                self.z.numpy().reshape(SIZE, SIZE).copy(),
                self.tags.numpy().reshape(SIZE, SIZE).astype("u1"),
            )
