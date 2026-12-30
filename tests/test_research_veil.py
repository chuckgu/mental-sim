"""The endoscope picture may look good but may not disagree with the meter."""

import base64
import unittest
from types import SimpleNamespace

import numpy as np

from drillbench.scope.optics import CAM, FOCAL, K, SIZE, project
from drillbench.studio.blood import Blood
from drillbench.studio.blood_optics import PathLength, observe
from drillbench.studio.cloud import (
    ASPIRATED,
    DEPOSITED,
    MARROW,
    MINERAL,
    SUSPENDED,
    Source,
)
from drillbench.studio.current import FREE, Boundary, Chamber, Fluid
from drillbench.studio.lamina import TOP
from drillbench.studio.particles import Particles
from drillbench.studio.pressure_flow import PressureFlow
from drillbench.studio.turbidity import QEXT, ROI, clarity
from drillbench.studio.veil import (
    DEEP,
    STAIN,
    below_roof,
    grains,
    haze,
    look,
    pieces,
    underwater,
    volume,
)
from drillbench.studio.visibility import Aperture

Y, X = np.mgrid[:SIZE, :SIZE] + 0.5 - 0.5 * SIZE
R2 = 4.0 * (X**2 + Y**2) / SIZE**2
CENTRE = R2 < 0.49


def cloud(n, *, seed=3, diameter=0.015, volume=2.0e-5, height=7.0):
    rng = np.random.default_rng(seed)
    phase = np.where(rng.random(n) < 0.8, MINERAL, MARROW)
    return Source(
        np.zeros(n),
        rng.uniform([-7.5, -7.5, -height], [7.5, 7.5, height], (n, 3)),
        np.zeros((n, 3)),
        np.full(n, diameter),
        np.where(phase == MINERAL, 2000.0, 980.0),
        np.full(n, volume),
        phase,
    )


def frame(source, status=SUSPENDED):
    n = len(source.time_s)
    return SimpleNamespace(
        ids=np.arange(n, dtype=np.int32),
        xyz=source.position_mm.astype(np.float32),
        status=np.full(n, status, np.uint8),
    )


def rays():
    right, down, front = CAM.axes
    d = front + (right * X[..., None] + down * Y[..., None]) * (
        (1.0 + K * R2) / FOCAL
    )[..., None]
    return d / np.linalg.norm(d, axis=2, keepdims=True)


class VeilTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fluid = Fluid(Chamber(1 / 3))
        cls.fluid.update(
            None, Boundary(tip=(0.0, 0.0, 40.0), mouth=None, irrigation=0.0)
        )
        cls.device = cls.fluid.device

    def test_drawn_haze_agrees_with_the_meter(self):
        source = cloud(40_000)
        snap = frame(source)
        p = Particles(self.fluid, source)
        p.end = len(snap.ids)
        p.status.assign(np.full(p.end, SUSPENDED, np.int32))
        measured = clarity(Aperture(p).observe())
        tau, _ = haze(source, snap.ids, snap.xyz, np.zeros((SIZE, SIZE)), self.device)
        drawn = np.exp(-tau[CENTRE]).mean()
        self.assertTrue(0.15 < measured < 0.85, measured)
        self.assertLess(abs(drawn - measured), 0.02)
        self.assertGreater(ROI.sum(), 5000)

    def test_a_picture_repeats_bit_for_bit(self):
        # Tens of thousands of packets reach each sum in another order every time.
        s = cloud(60000, volume=4.0e-6)
        wall = np.full((SIZE, SIZE), 25.0, np.float32)
        grey = np.full((SIZE, SIZE, 3), 0.5, np.float32)
        first = underwater(s, frame(s), grey, wall, 0.0, self.device)
        for _ in range(4):
            again = underwater(s, frame(s), grey, wall, 0.0, self.device)
            np.testing.assert_array_equal(again, first)

    def test_haze_ends_at_the_surface_of_its_own_pixel(self):
        # Constant extinction inside the box and a step in depth at one column.
        n = 45
        side = (np.arange(n) - n // 2) / 3.0
        at = np.stack(np.meshgrid(side, side, side, indexing="ij"), -1).reshape(-1, 3)
        count = len(at)
        source = Source(
            np.zeros(count),
            at,
            np.zeros_like(at),
            np.full(count, 0.015),
            np.full(count, 2000.0),
            np.full(count, 0.05 * 0.015 / 3.0 / 27.0),
            np.full(count, MINERAL),
        )
        depth = np.where(X < 0, 19.0, 23.0)
        tau, _ = haze(source, np.arange(count), at, depth, self.device)
        eye, d = CAM.origin - TOP, rays()
        roof = (n / 6.0 - eye[2]) / d[..., 2]
        path = depth / (d @ CAM.axes[2]) - roof
        row = np.s_[330:390, 300:420]
        np.testing.assert_allclose(tau[row], 0.05 * path[row], rtol=0.02)
        step = tau[330:390, 360] - tau[330:390, 359]
        np.testing.assert_allclose(step, 0.05 * 4.0, rtol=0.05)

    def test_grains_keep_their_volume_and_never_flicker(self):
        source = cloud(20_000, diameter=0.3, volume=6.0e-4)
        snap = frame(source)
        first = pieces(source, snap.ids, snap.xyz, snap.status, 0.0)
        later = pieces(source, snap.ids, snap.xyz, snap.status, 2.7)
        for i in (0, 1, 2, 4):
            np.testing.assert_array_equal(first[i], later[i])
        shown = (np.pi / 6.0 * first[1] ** 3).sum()
        expected = source.volume_mm3.sum()
        error = np.pi / 6.0 * 0.3**3 * np.sqrt(expected / (np.pi / 6.0 * 0.3**3))
        self.assertLess(abs(shown - expected), 4.0 * error)

    def test_a_grain_is_drawn_at_its_place_and_hidden_by_a_nearer_surface(self):
        source = cloud(1, diameter=0.6, volume=np.pi / 6.0 * 0.6**3 * 1.0001)
        source.phase[:] = MINERAL
        at = np.array([[0.4, -0.3, 1.0]])
        uv, z = project(at + TOP)
        x, y = np.round(uv[0]).astype(int)
        black = np.zeros((SIZE, SIZE, 3), np.float32)
        for wall, seen in ((float(z[0]) + 3.0, True), (float(z[0]) - 3.0, False)):
            with self.subTest(wall=wall):
                depth = np.full((SIZE, SIZE), wall)
                status = np.array([SUSPENDED])
                rgb, near = grains(
                    source, np.array([0]), at, status, black, depth, 0.0, self.device
                )
                lit = np.argwhere(rgb.sum(axis=2) > 0)
                self.assertEqual(bool(len(lit)), seen)
                if seen:
                    radius = 0.5 * FOCAL * 0.6 / z[0]
                    miss = np.linalg.norm(lit.mean(axis=0) - (y, x)) / radius
                    self.assertLess(miss, 0.3)
                    self.assertAlmostEqual(near[y, x], z[0], places=3)

    def test_fragments_cover_the_area_of_their_diameter(self):
        # 144 separate stones on a lattice facing the lens, all at one depth.
        eye, (right, down, front) = CAM.origin - TOP, CAM.axes
        u, v = (a.ravel() for a in np.mgrid[-5.5:6, -5.5:6] * 0.8)
        at = eye + front * 20.0 + right * u[:, None] + down * v[:, None]
        n = len(at)
        source = cloud(n, diameter=0.4, volume=np.pi / 6.0 * 0.4**3 * 1.0001)
        source.phase[:] = MINERAL
        black = np.zeros((SIZE, SIZE, 3), np.float32)
        rgb, _ = grains(
            source,
            np.arange(n),
            at,
            np.full(n, SUSPENDED),
            black,
            np.zeros((SIZE, SIZE)),
            0.0,
            self.device,
        )
        disc = np.pi * (0.5 * FOCAL * 0.4 / 20.0) ** 2
        self.assertLess(abs((rgb.sum(axis=2) > 0).sum() / (n * disc) - 1.0), 0.08)

    def test_fat_on_the_lid_is_behind_the_lens(self):
        source = cloud(400, diameter=0.1, volume=5.0e-4)
        source.phase[:] = MARROW
        snap = frame(source)
        eye, front = CAM.origin - TOP, CAM.axes[2]
        snap.xyz[:] = eye + front * (8.0 - eye[2]) / front[2]
        snap.xyz[:, 2] = 7.9999
        self.assertFalse(below_roof(snap.xyz).any())
        grey = np.full((SIZE, SIZE, 3), 0.4, np.float32)
        depth = np.full((SIZE, SIZE), 23.0)
        clear = underwater(source, snap, grey, depth, 0.0, self.device)
        np.testing.assert_allclose(clear[CENTRE], 0.4, atol=1.0e-6)
        snap.xyz[:, 2] = 7.5
        cloudy = underwater(source, snap, grey, depth, 0.0, self.device)
        self.assertGreater(abs(cloudy - clear).max(), 0.05)

    def test_drawn_blood_agrees_with_the_meter(self):
        # Two plumes over a flat bed at z = -2, with haze in the same water.
        source = cloud(20_000)
        source.position_mm[:, 2] = 2.75 + 0.6 * source.position_mm[:, 2]
        snap = frame(source)
        f = PressureFlow()
        x, y, z = f.box.xyz
        f.geometry(
            np.broadcast_to(z < -2.0, f.box.shape),
            Boundary(tip=(0.0, 0.0, 18.0), irrigation=0.0),
        )
        plume = 0.02 * np.exp(-((x - 1.0) ** 2 + y**2) / 6.0 - (z + 1.0) ** 2 / 9.0)
        plume = plume + 0.008 * np.exp(-((x + 3.0) ** 2 + (y - 2.0) ** 2) / 4.0)
        blood = Blood(f)
        blood.seed(np.where(f.kind.numpy() == FREE, plume, 0.0))
        p = Particles(f, source)
        p.end = len(snap.ids)
        p.status.assign(np.full(p.end, SUSPENDED, np.int32))
        meter = Aperture(p)
        measured = observe(meter, PathLength(blood, meter)).field
        eye, d = CAM.origin - TOP, rays()
        bed = (-2.0 - eye[2]) / d[..., 2] * (d @ CAM.axes[2])
        tau, length, _ = look(
            source,
            snap.ids,
            snap.xyz,
            bed,
            self.device,
            blood.concentration.numpy().astype(np.float32),
            f.box.pitch,
        )
        for i in range(3):
            stained = np.exp(-STAIN[i] * length[CENTRE])
            drawn = stained.mean(), (stained * np.exp(-tau[CENTRE])).mean()
            for a, b in zip(drawn, (measured.blood[i], measured.combined[i])):
                self.assertLess(abs(a - b), 0.02)
        self.assertLess(measured.blood[1], 0.75)
        self.assertGreater(measured.blood[0], measured.blood[1] + 0.15)

    def test_blood_reddens_only_what_is_behind_it(self):
        source = cloud(1)
        snap = frame(source, ASPIRATED)
        eye, d = CAM.origin - TOP, rays()
        flat = np.full((SIZE, SIZE, 3), 0.6, np.float32)
        near, far = ((z - eye[2]) / d[..., 2] * (d @ CAM.axes[2]) for z in (3.0, -4.0))
        clear = underwater(source, snap, flat, far, 0.0, self.device)
        # A flat layer of diluted blood between the two surfaces.
        box = Chamber(1 / 3)
        z = np.broadcast_to(box.xyz[2], box.shape)
        snap.blood = np.where(abs(z) < 0.6, 0.03, 0.0).astype(np.float32)
        snap.pitch_mm = box.pitch
        keep = snap.blood.copy()
        front = underwater(source, snap, flat, near, 0.0, self.device)
        np.testing.assert_allclose(front[CENTRE], clear[CENTRE], atol=1.0e-6)
        seen = underwater(source, snap, flat, far, 0.0, self.device)[CENTRE]
        thick = (abs(box.xyz[2]) < 0.6).sum() * box.pitch
        whole = 0.03 * thick / abs(d[..., 2][CENTRE])
        for value, stain, deep in zip(seen.T, STAIN, DEEP, strict=True):
            passed = np.exp(-stain * whole)
            own = value - 0.6 * passed
            self.assertGreater(own.min(), -0.012)
            self.assertLess((own - 1.32 * deep * (1.0 - passed)).max(), 0.012)
        self.assertTrue(np.all(np.diff(seen, axis=1) < -0.05))
        np.testing.assert_array_equal(snap.blood, keep)

    def test_the_3d_view_gets_the_same_matter_at_the_same_place(self):
        source = cloud(20000)
        snap = frame(source)
        # Blood on its own grid, half a cell off in z, rising along x and z.
        snap.pitch_mm = 1.0 / 3.0
        shape = (51, 51, 50)
        x, _, z = ((np.arange(n) - 0.5 * (n - 1)) * snap.pitch_mm for n in shape)
        ramp = 0.30 + 0.02 * x[:, None, None] + 0.01 * z
        snap.blood = np.broadcast_to(ramp, shape).astype(np.float32)

        def read(sent):
            level = np.frombuffer(base64.b64decode(sent["levels"]), "u1") / 255.0
            return np.moveaxis(level.reshape(*sent["shape"][::-1], 2) ** 2, -1, 0)

        sent = volume(source, snap, None)
        haze_mm, red = read(sent)
        haze_mm = haze_mm * sent["full_per_mm"][0]
        q = np.where(source.phase == MINERAL, *QEXT)
        area = (1.5 * q * source.volume_mm3 / source.diameter_mm).sum()
        self.assertAlmostEqual(haze_mm.sum() * sent["step_mm"] ** 3 / area, 1.0, 2)
        k, j, i = np.indices(red.shape)
        at = np.array(sent["low_mm"]) - TOP
        px = at[0] + (i + 0.5) * sent["step_mm"]
        pz = at[2] + (k + 0.5) * sent["step_mm"]
        np.testing.assert_allclose(red, 0.30 + 0.02 * px + 0.01 * pz, atol=0.004)
        # Settled matter is part of the bone surface, not of the water.
        snap.status[:] = DEPOSITED
        self.assertEqual(read(volume(source, snap, None))[0].max(), 0.0)

    def test_only_material_in_the_water_is_drawn_and_inputs_stay(self):
        source = cloud(3000, volume=1.0e-4)
        snap = frame(source, ASPIRATED)
        rgb = np.random.default_rng(1).random((SIZE, SIZE, 3)).astype(np.float32)
        depth = np.full((SIZE, SIZE), 22.0)
        keep = rgb.copy(), depth.copy(), snap.xyz.copy()
        out = underwater(source, snap, rgb, depth, 1.0, self.device)
        np.testing.assert_allclose(out[CENTRE], rgb[CENTRE], atol=1.0e-6)
        snap.status[:] = SUSPENDED
        snap.status[::2] = DEPOSITED
        out = underwater(source, snap, rgb, depth, 1.0, self.device)
        self.assertGreater(abs(out - rgb)[CENTRE].mean(), 0.01)
        for before, after in zip(keep, (rgb, depth, snap.xyz), strict=True):
            np.testing.assert_array_equal(before, after)


if __name__ == "__main__":
    unittest.main()
