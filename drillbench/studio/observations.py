"""Aligned first-hit channels and calibration for the synthetic scope."""

import base64

import cv2
import numpy as np

from ..scope.optics import CAM, FOCAL, K, SIZE
from ..atlas.section import section

LABELS = {
    0: "background",
    22: "L3",
    23: "L4",
    24: "L5",
    25: "cut",
    50: "sac",
    53: "root",
    63: "ligament",
    71: "muscle",
    91: "tip",
    92: "shaft",
}
COLORS = {
    0: (9, 15, 24),
    22: (169, 172, 175),
    23: (227, 206, 173),
    24: (145, 155, 154),
    25: (219, 126, 75),
    50: (102, 173, 225),
    53: (253, 209, 93),
    63: (181, 151, 78),
    71: (200, 87, 79),
    91: (94, 239, 203),
    92: (123, 145, 177),
}


def capture(w):
    w.capture_geometry = True
    try:
        w.lab.render(w)
        return w.rgb.copy(), w.depth.copy(), w.tags.copy()
    finally:
        w.capture_geometry = False
        w.depth = w.tags = None


def metadata(w):
    return dict(
        step=w.k,
        time=w.tick * 0.002,
        case=w.bone.meta["case"],
        tool=w.tool,
        tip_mm=w.arm.tip.tolist(),
        fixture_to_ras=w.bone.meta["fixture_to_ras"],
        origin_mm=list(CAM.origin),
        rotation=CAM.axes.tolist(),
        focal=float(FOCAL),
        center=[(SIZE - 1) / 2] * 2,
        radial_k=float(K),
        size=[SIZE, SIZE],
        depth_mm_unit=0.005,
        labels=LABELS,
        colors=COLORS,
        model="First mesh hit before transport. Zero is a miss. Axial depth, pixel centres.",
    )


def png(array):
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(array))
    if not ok:
        raise RuntimeError("Encoding failed")
    return base64.b64encode(buf).decode("ascii")


def sensor(w):
    rgb, z, tags = capture(w)
    raw = np.clip(np.rint(z / 0.005), 0, 65535).astype("<u2")
    palette = np.zeros((256, 3), dtype="u1")
    for key, value in COLORS.items():
        palette[key] = value
    near = np.clip((60.0 - z) * (255.0 / 50.0), 0, 255).astype("u1")
    depth_preview = cv2.applyColorMap(near, cv2.COLORMAP_TURBO)
    depth_preview[raw == 0] = 0
    return dict(
        rgb=png(rgb[:, :, ::-1]),
        depth=png(raw),
        tags=png(tags),
        section=png(section(w)[:, :, ::-1]),
        tagsPreview=png(palette[tags][:, :, ::-1]),
        depthPreview=png(depth_preview),
        info=metadata(w),
    )
