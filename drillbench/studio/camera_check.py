"""Independent CPU intersection check for exported first-hit depth and labels."""

from __future__ import annotations

import numpy as np

from .bench import report
from .catalog import clean_document
from .core import check, evidence
from .observations import metadata
from .recording import directions

SEED = 314159
# Half a 0.005 mm depth unit plus a separate 0.0005 mm numerical allowance.
DEPTH_TOLERANCE = 0.003


def first_hit(vertices, faces, ids, rays):
    """Double-precision Möller–Trumbore on camera-space triangles.

    Rays have camera Z=1, so their hit parameter is axial depth. A projected
    bounding box is valid only if every corner is in front of the camera.
    Keep triangles crossing the camera plane in every candidate list.
    """
    rays = np.asarray(rays, dtype="d")
    depth = np.zeros(len(rays))
    tags = np.zeros(len(rays), dtype=np.uint8)
    if not len(rays):
        return depth, tags
    check(np.all(rays[:, 2] == 1))
    xyz = np.asarray(vertices, dtype="d")
    uv = xyz[:, :2] / np.where(xyz[:, 2:] > 0, xyz[:, 2:], 1.0)
    coords = uv[faces]
    zs = xyz[faces, 2]
    lo = coords.min(axis=1) - 1.0e-12
    hi = coords.max(axis=1) + 1.0e-12
    near = zs.min(axis=1) <= 0
    lo[near] = -np.inf
    hi[near] = np.inf
    keep = (zs.max(axis=1) > 0) & (zs.min(axis=1) <= 140)
    keep &= (lo <= rays[:, :2].max(axis=0)).all(axis=1)
    keep &= (hi >= rays[:, :2].min(axis=0)).all(axis=1)
    a, b, c = xyz[faces[keep]].transpose(1, 0, 2)
    material = np.asarray(ids)[keep]
    left, top = lo[keep].T.copy()
    right, bottom = hi[keep].T.copy()
    e1 = b - a
    e2 = c - a
    q = np.cross(-a, e1)
    numerator = np.einsum("ij,ij->i", e2, q)
    for i, ray in enumerate(rays):
        x, y, _ = ray
        idx = np.flatnonzero((left <= x) & (x <= right) & (top <= y) & (y <= bottom))
        if not len(idx):
            continue
        p = np.cross(ray, e2[idx])
        det = np.einsum("ij,ij->i", p, e1[idx])
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1.0e-14)
        u = -np.einsum("ij,ij->i", a[idx], p) * inv
        v = (q[idx] @ ray) * inv
        z = numerator[idx] * inv
        hit = (
            (u >= -1.0e-12)
            & (v >= -1.0e-12)
            & (u + v <= 1.0 + 1.0e-12)
            & (z > 0)
            & (z * np.linalg.norm(ray) <= 140.0)
        )
        if hit.any():
            j = int(np.argmin(np.where(hit, z, np.inf)))
            depth[i] = z[j]
            tags[i] = material[idx[j]]
    return depth, tags


def sample_pixels(tags, count, seed):
    """Half uniform. Enrich the rest with label boundaries and instruments."""
    gen = np.random.default_rng(seed)
    edges = np.zeros(tags.shape, bool)
    edges[1:] |= tags[1:] != tags[:-1]
    edges[:, 1:] |= tags[:, 1:] != tags[:, :-1]
    chosen = set()
    chosen.update(
        map(int, gen.choice(tags.size, count - count // 4 * 2, replace=False))
    )
    for region in (edges, (tags == 91) | (tags == 92) | (tags == 25)):
        pool = np.flatnonzero(region)
        if len(pool):
            selected = gen.choice(pool, min(len(pool), count // 4), replace=False)
            chosen.update(map(int, selected))
    while len(chosen) < count:
        chosen.add(int(gen.integers(tags.size)))
    return np.column_stack(np.unravel_index(sorted(chosen), tags.shape)[::-1])


def compare_frame(frame, mesh, count):
    info = frame.info
    uv = sample_pixels(frame.tags, count, SEED + frame.tick)
    x, y = uv.T
    inside = ((uv - info["center"]) ** 2).sum(axis=1) < (info["size"][0] / 2) ** 2
    photo = frame.tags[y, x]
    observed = frame.depth_mm[y, x].astype("d")
    v, f, _, ids = mesh
    verts = (v - info["origin_mm"]) @ np.asarray(info["rotation"]).T
    expected = np.zeros(count)
    labels = np.zeros(count, dtype=np.uint8)
    expected[inside], labels[inside] = first_hit(
        verts, f, ids, directions(info, uv[inside])
    )
    delta = np.abs(expected - observed)
    both = (observed > 0) & (expected > 0)
    mismatch = photo != labels
    miss = (observed > 0) != (expected > 0)
    depth_error = (delta > DEPTH_TOLERANCE) & both
    exceptions = []
    for i in np.flatnonzero(mismatch | miss | depth_error)[:8]:
        exceptions.append(
            dict(
                uv=uv[i].tolist(),
                expected_label=int(labels[i]),
                exported_label=int(photo[i]),
                expected_mm=float(expected[i]),
                exported_mm=float(observed[i]),
            )
        )
    return dict(
        tick=frame.tick,
        rays=count,
        matched_hits=int(both.sum()),
        label_mismatches=int(mismatch.sum()),
        hit_mismatches=int(miss.sum()),
        depth_outliers=int(depth_error.sum()),
        max_abs_depth_mm=float(delta[both].max(initial=0.0)),
        sum_abs_depth_mm=float(delta[both].sum()),
        examples=exceptions,
    )


def compare_sequence(engine, sequence, *, rays=128):
    if type(rays) is not int or not 0 <= rays <= 4096:
        raise ValueError("Expected 0 to 4096 rays per frame")
    doc = clean_document(sequence.document)
    # In-memory traces are tuples, exported JSON uses arrays.
    if evidence(report(engine, **doc)) != evidence(sequence.report):
        raise ValueError("Exported report differs from the replay")
    per_frame = []
    tag_counts = np.zeros(256, dtype=np.int64)
    for frame in sequence:
        w = engine.seek(doc["project"], doc["index"], frame.tick)
        expected = metadata(w)
        for key in ("labels", "colors"):
            expected[key] = {str(k): v for k, v in expected[key].items()}
        if evidence(expected) != evidence(frame.info):
            raise ValueError(f"Sensor metadata differs at tick {frame.tick}")
        tag_counts += np.bincount(frame.tags.ravel(), minlength=len(tag_counts))
        if rays:
            per_frame.append(compare_frame(frame, w.geo.compose(w, w.smooth), rays))
    totals = {
        key: sum(row[key] for row in per_frame)
        for key in (
            "rays",
            "matched_hits",
            "label_mismatches",
            "hit_mismatches",
            "depth_outliers",
        )
    }
    maximum = max((r["max_abs_depth_mm"] for r in per_frame), default=None)
    mean = (
        sum(row["sum_abs_depth_mm"] for row in per_frame) / totals["matched_hits"]
        if totals["matched_hits"]
        else None
    )
    return dict(
        format="drillbench.camera-check/1",
        trajectory=sequence.digest,
        case=doc["project"]["case"],
        engine=doc["project"]["engine"],
        selected_path=doc["index"],
        frames=len(sequence),
        ticks=list(sequence.ticks),
        pixels=int(tag_counts.sum()),
        label_pixels={str(i): int(n) for i, n in enumerate(tag_counts) if n},
        sample_seed=SEED,
        rays_per_frame=rays,
        depth_tolerance_mm=DEPTH_TOLERANCE,
        max_abs_depth_mm=maximum,
        mean_abs_depth_mm=mean,
        **totals,
        checks=per_frame,
    )
