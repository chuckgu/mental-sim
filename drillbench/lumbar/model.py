"""L3–L5 geometry in v0.3 coordinates. Priors are for VerSe 005 only."""
from dataclasses import dataclass
from pathlib import Path
import hashlib

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from ..spine.anatomy import ASSETS, mask

BASE = ASSETS.parents[1]
CT = BASE / 'assets/v4/verse005.nii.gz'
SEG = ASSETS / 'spine/verse005_seg.nii.gz'
DIGEST = {
    CT: 'bbf7e9ee9576d8b85784112e15f5df3a0877d7a574e733497c2ac7fd143c7cfa',
    SEG: 'd56af4e19b21f1335b156e66ef3f7d487be11fb3e2b545496f0675050a30f2b5'
}
LOW = np.array([-63, -62, -42])
HIGH = np.array([63, 65, 89])
# ID, name, group, evidence, colour. Shells and nuclei share their interface.
PARTS = {
    22: ('L3 요추', 'bone', 'label', '#e9d6ba'),
    23: ('L4 요추', 'bone', 'label', '#f2d8b3'),
    24: ('L5 요추', 'bone', 'label', '#e9d6ba'),
    31: ('L3–4 섬유륜', 'disc', 'shape', '#67aaa9'),
    32: ('L4–5 섬유륜', 'disc', 'shape', '#67aaa9'),
    41: ('L3–4 수핵', 'disc', 'prior', '#b3e6e1'),
    42: ('L4–5 수핵', 'disc', 'prior', '#b3e6e1'),
    50: ('경막낭', 'sac', 'prior', '#8bbddc'),
    51: ('L3 좌측 신경근 경로', 'root', 'prior', '#ffb83c'),
    52: ('L3 우측 신경근 경로', 'root', 'prior', '#ffb83c'),
    53: ('L4 좌측 신경근 경로', 'root', 'prior', '#ffb83c'),
    54: ('L4 우측 신경근 경로', 'root', 'prior', '#ffb83c'),
    61: ('L3–4 좌측 황색인대', 'lf', 'prior', '#b1bd63'),
    62: ('L3–4 우측 황색인대', 'lf', 'prior', '#b1bd63'),
    63: ('L4–5 좌측 황색인대', 'lf', 'prior', '#b1bd63'),
    64: ('L4–5 우측 황색인대', 'lf', 'prior', '#b1bd63'),
    71: ('좌측 척추주위근 영역', 'muscle', 'ct_roi', '#b4534c'),
    72: ('우측 척추주위근 영역', 'muscle', 'ct_roi', '#b4534c'),
    73: ('좌측 대요근 영역', 'psoas', 'ct_roi', '#cb7864'),
    74: ('우측 대요근 영역', 'psoas', 'ct_roi', '#cb7864'),
}


def main_component(m):
    ids, count = ndi.label(m)
    if not count:
        raise ValueError('Empty region')
    return ids == (1 + np.argmax(np.bincount(ids.ravel())[1:]))


def read_source():
    for path, sha in DIGEST.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f'{path.name}: landmarks require VerSe 005, expected {sha}')
    lab, c = mask()
    ct, seg = [nib.as_closest_canonical(nib.load(f)) for f in (CT, SEG)]
    if ct.shape != seg.shape or not np.allclose(ct.affine, seg.affine):
        raise ValueError('Mismatched CT and label grids')
    vol = np.asarray(ct.dataobj).transpose(0, 2, 1)[:, :, ::-1]
    crop = tuple(slice(s, t+1) for s, t in zip(c+LOW, c+HIGH))
    # world (R, S, P) millimetres -> original, canonical NIfTI indices -> RAS
    x, y, z = c
    transform = ct.affine @ np.array([[1,0,0,x], [0,0,-1,ct.shape[1]-1-z],
                                      [0,1,0,y], [0,0,0,1]])
    return lab[crop], vol[crop].copy(), transform


def interp(axis, values, y):
    return PchipInterpolator(axis, values)(np.clip(y, axis[0], axis[-1]))


def tube(x, y, z, controls, radii):
    t = np.linspace(0, len(controls)-1, 500)
    pts = PchipInterpolator(np.arange(len(controls)), controls)(t)
    r = np.interp(t, np.arange(len(controls)), radii)
    box = np.where((x >= pts[:,0].min()-3) & (x <= pts[:,0].max()+3) &
                   (y >= pts[:,1].min()-3) & (y <= pts[:,1].max()+3) &
                   (z >= pts[:,2].min()-3) & (z <= pts[:,2].max()+3))
    d, i = cKDTree(pts).query(np.stack(box, axis=-1) + LOW)
    m = np.zeros(HIGH-LOW+1, bool)
    m[box] = d <= r[i]
    return m


@dataclass
class Lumbar:
    hu: np.ndarray
    labels: np.ndarray
    to_ras: np.ndarray
    anchors: list

    def points(self, k):
        return np.argwhere(self.labels == k) + LOW

    def surface(self, k):
        m = self.labels == k
        return np.argwhere(m & ~ndi.binary_erosion(m)) + LOW

    def add_interface(self, i, j, role):
        # Discrete shared faces, averaged here only for marker placement.
        # Retain one real face centre nearest the average instead of a point in air.
        a, b = self.labels == i, self.labels == j
        faces = []
        for axis in range(3):
            s, t = [slice(None)]*3, [slice(None)]*3
            s[axis], t[axis] = slice(None,-1), slice(1,None)
            s, t = tuple(s), tuple(t)
            pts = np.argwhere((a[s] & b[t]) | (a[t] & b[s])) + LOW
            faces.append(pts + .5 * np.eye(3)[axis])
        faces = np.concatenate(faces)
        if not len(faces):
            raise ValueError(f'Missing interface {i} {j}')
        point = faces[np.argmin(np.linalg.norm(faces-faces.mean(0), axis=1))]
        self.anchors.append(dict(parts=[i,j], role=role, faces=len(faces), marker=point.tolist()))


def build():
    source, hu, transform = read_source()
    x, y, z = np.ogrid[tuple(slice(s, t+1) for s, t in zip(LOW, HIGH))]
    labels = np.where((source >= 22) & (source <= 24), source, 0).astype('u1')
    model = Lumbar(hu, labels, transform, [])
    def place(k, region):
        # Priority is explicit. No overwriting bones, earlier tissues, or adjacent levels.
        available = region & (source == 0) & (labels == 0)
        labels[main_component(available)] = k

    # Limit the footprint to the projected endplates. Only include gaps between
    # the actual two labels, excluding canals, facet joints and unrelated air.
    for i, (cx, cz, rx, rz) in enumerate([(-.5,-15,24,16), (1,-11.5,25,17)]):
        upper, lower = labels == 22+i, labels == 23+i
        top = np.min(np.where(upper,y,999),axis=1,keepdims=True)
        bottom = np.max(np.where(lower,y,-999),axis=1,keepdims=True)
        r2 = ((x-cx)/rx)**2 + ((z-cz)/rz)**2
        gap = ((top-bottom >= 2) & (top-bottom <= 21) &
               (top > y) & (y > bottom) & (r2 <= 1))
        disc = main_component(ndi.binary_opening(gap))
        core = ((x-cx)/(rx*.55))**2 + ((z-cz-1)/(rz*.53))**2
        nucleus = core < 1
        place(31+i, disc & ~nucleus)
        place(41+i, nucleus & disc)

    # These are case-specific synthetic priors. The sac is an envelope including
    # its contents. No attempt is made to label individual intrathecal fibres.
    levels = [-45,-36,-25,-17,-9,0,10,20,32,44,51]
    mid = interp(levels, [3,3,2.3,1.7,1.1,1,.5,.2,-.4,-1,-1], y)
    depth = interp(levels, [24,21,16.8,13,12,9.4,8,8,8,8,9], y)
    height = interp(levels, [5,5.3,5.6,5,4.8,5,5.5,5.6,6,5.4,5], y)
    width = interp(levels, [6,6.4,7,8,8.3,8.4,8.6,8.7,8.4,8,8], y)
    sac = ((x-mid)/width)**2 + ((z-depth)/height)**2 <= 1.
    place(50, sac & (y>=-44) & (y<=50))
    for side, sign in enumerate((-1,1)):
        for j, knots in enumerate((
            [(5,35,7), (9,30,6), (13,26,6), (18,23,5), (23,19,3), (29,14,-1)],
            [(6,5,9), (10,0,8.3), (14,-5,8), (19,-10,7.5), (24,-14,5), (30,-19,2)]
        )):
            line = [(sign*u + (j if j else -.4),v,w) for u,v,w in knots]
            place(51 + side + j*2, tube(x,y,z,line,[1.6,1.8,1.7,2.25,1.85,1.35]))
        # Paired curved bands between adjacent arches. Crop by the bony surfaces.
        for j, (cy,cz) in enumerate(((17,22.3),(-13,27.3))):
            v = y-cy
            lateral = (x-mid)*sign
            band_z = cz - .96*lateral - (.01 if j==0 else .13)*v
            band = ((v>=-10)&(v<=10)&(lateral>.25)&(lateral<=9) &
                    (abs(z-band_z)<1.85))
            place(61+side+2*j, band)

    # Corral two muscle compartments per side using this CT's posterior and
    # lateral soft-tissue envelopes, then regularise the noisy intensity field.
    smooth = ndi.gaussian_filter(hu.astype('f'),1.45)
    signal = (smooth>-9) & (smooth<106) & (source==0)
    yref = [-55,-36,-15,5,25,51,59]
    for side, sign in enumerate((-1,1)):
        lateral = sign*(x-mid)
        u = interp(yref,[30,32,34,34,33,31,30],y)
        w = interp(yref,[47,47,46,44,42,40,38],y)
        inner = 22 + 10*np.clip(1-(lateral-3)/25,0,1)
        post = (((lateral-u)/32)**2 + ((z-w)/31)**2 < 1.1) & (z>inner-5)
        post &= (y>=-52)&(y<=55)&(lateral>4)&(lateral<62)
        u = interp(yref,[49,48,42,38,35,32,30],y)
        w = interp(yref,[-15,-12,-11,-10,-10,-9,-9],y)
        ant = (((lateral-u)/17)**2+((z-w)/22)**2<1) & (y>=-52)&(y<=55)
        for k, roi in [(71+side,post),(73+side,ant)]:
            seed = main_component(ndi.binary_opening(signal & roi, iterations=2))
            cleaned = ndi.binary_fill_holes(ndi.binary_closing(seed, iterations=3))
            place(k, (ndi.gaussian_filter(cleaned.astype('f'),1.35)>.46) & roi)

    for i in range(2):
        for bone in (22+i,23+i):
            model.add_interface(31+i,bone,'endplate')
            for side in range(2):
                model.add_interface(61+2*i+side,bone,'attachment')
        model.add_interface(31+i,41+i,'radial')
        for side in range(2):
            model.add_interface(51+2*i+side,50,'sleeve')
    for k in (71,72):
        for bone in (22,23,24):
            p, q = model.surface(k), model.surface(bone)
            dist, ids = cKDTree(q).query(p)
            idx = np.argmin(dist)
            model.anchors.append(dict(parts=[k,bone],role='proximity',
                marker=p[idx].tolist(), other=q[ids[idx]].tolist(),
                center_distance_mm=round(float(dist[idx]),4)))
    return model
