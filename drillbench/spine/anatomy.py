"""Geometry of the fixed VerSe 005 phantom. Lengths here are millimetres."""
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

ASSETS = Path(__file__).resolve().parents[2] / "assets/v3"
STEP = 1/3
VOL = STEP**3
RADIUS = 1.65
LO = np.array([-18, -12, 14])
HI = np.array([-2, 6, 40])
SHAPE = tuple(np.rint((HI-LO)/STEP).astype(int)+1)
GOAL = (-12.25, -7.75, -6.25, .25)
DEPTH = 1.65
# Illustrative protected tube. Manually placed, not a segmented tissue.
GUIDE = np.array([[-49,4,32],[-40,4,29],[-30,3,22],[-20,3,17],[-10,2,15],
                  [0,2,11],[10,1,9],[25,0,9],[40,0,10],[55,1,13],[70,2,14],
                  [85,3,21],[100,2,23],[114,4,30],[124,4,32]])
GUARD_R = 5.


def mask():
    src = nib.as_closest_canonical(nib.load(ASSETS/"spine/verse005_seg.nii.gz"))
    if not np.allclose(src.affine[:3,:3], np.eye(3), atol=1e-4):
        raise ValueError("Expected axis-aligned 1 mm RAS labels from verse005")
    # RAS -> right, superior, posterior. A proper rotation, no mirroring.
    labels = np.asarray(src.dataobj, dtype=np.uint8).transpose(0,2,1)[:,:,::-1].copy()
    center = np.rint(np.argwhere(labels==23).mean(0)).astype(int)
    return labels, center


def mesh(field, axes):
    v, f, _, _ = marching_cubes(field, .5, gradient_direction="ascent",
                                allow_degenerate=False)
    pts = np.stack([np.interp(c, np.arange(len(a)), a) for c,a in zip(v.T,axes)], 1)
    return pts, f


def envelope(x, y, depth, margin=0.):
    x0,x1,y0,y1 = GOAL
    return ((x>=x0-margin) & (x<=x1+margin) & (y>=y0-margin) &
            (y<=y1+margin) & (depth>=0) & (depth<=DEPTH+margin))


class Anatomy:
    def __init__(self):
        self.labels, self.center = mask()
        self.axes = tuple(np.linspace(l,h,n) for l,h,n in zip(LO,HI,SHAPE))
        self.src = ndi.gaussian_filter((self.labels==23).astype('f'), .68)
        self.initial = self.sample(self.axes)
        x,y,z = self.axes[0][:,None,None],self.axes[1][None,:,None],self.axes[2][None,None,:]
        # Interpolate the 0.5 isosurface of the dorsal sheet.
        top = SHAPE[2]-1 - np.argmax((self.initial>=.5)[:,:,::-1],axis=2)
        grid = np.indices(top.shape)
        idx = np.minimum(top, SHAPE[2]-2)
        a = self.initial[grid[0],grid[1],idx]
        b = self.initial[grid[0],grid[1],idx+1]
        self.top = LO[2]+STEP*(idx+np.clip((a-.5)/np.maximum(a-b,1e-6),0,1))
        dep = self.top[:,:,None]-z
        self.goal = envelope(x,y,dep) & (self.initial>=.5)
        self.allowed = envelope(x,y,dep,1.2) & (self.initial>=.5)
        u = np.arange(-49,124.01,.25)
        path = CubicSpline(GUIDE[:,0], GUIDE[:,1:])(u)
        self.guard = np.c_[path[:,0],u,path[:,1]]
        self.guard_tree = cKDTree(self.guard)
        others = np.argwhere((self.labels>0)&(self.labels!=23)) - self.center
        self.others = cKDTree(others)
        l4 = np.argwhere(self.labels==23) - self.center
        self.fixed = cKDTree(l4[((l4<LO)|(l4>HI)).any(1)])

    def sample(self, axes):
        ijk = np.array(np.meshgrid(*[a+o for a,o in zip(axes,self.center)],indexing="ij"))
        return ndi.map_coordinates(self.src,ijk,order=1)

    def height(self, x, y):
        return ndi.map_coordinates(self.top, [[(x-LO[0])/STEP],[(y-LO[1])/STEP]],order=1)[0]

    def meshes(self):
        for label in range(20,25):
            if label!=23:
                field = ndi.gaussian_filter((self.labels==label).astype('f'), .68)
                yield mesh(field, [np.arange(n)-c for n,c in zip(field.shape,self.center)])
                continue
            # Refine near the cut, sharing grid vertices with the removable region.
            axes = [np.r_[np.arange(-c,l), a, np.arange(h+1,n-c)]
                    for n,c,l,h,a in zip(self.labels.shape,self.center,LO,HI,self.axes)]
            v,f = mesh(self.sample(axes),axes)
            centroids = v[f].mean(1)
            outside = ((centroids<LO-1e-5)|(centroids>HI+1e-5)).any(1)
            used, inverse = np.unique(f[outside].ravel(),return_inverse=True)
            yield v[used],inverse.reshape(-1,3)


class Stock:
    """Mutable solid. Wear and reaction come from the same occupied samples."""
    def __init__(self, anatomy):
        self.anatomy = anatomy
        self.field = anatomy.initial.copy()
        self.wear = np.zeros_like(self.field)
        self.removed = []
        self.hit = self.spill = 0
        self.xyz = np.moveaxis(np.array(np.meshgrid(*anatomy.axes,indexing="ij")),0,-1)

    def contact(self, pos, speed, hardness, dt):
        if np.any(pos>HI+RADIUS) or np.any(pos<LO-RADIUS):
            return np.zeros(3)
        lo = np.maximum(np.floor((pos-RADIUS-LO)/STEP).astype(int),0)
        hi = np.minimum(np.ceil((pos+RADIUS-LO)/STEP).astype(int)+1,SHAPE)
        sl = tuple(map(slice,lo,hi))
        inside = self.field[sl]>=.5
        delta = pos-self.xyz[sl]
        r2 = np.einsum('...i,...i->...',delta,delta)
        overlap = inside & (r2<RADIUS**2)
        if not overlap.any():
            return np.zeros(3)
        r = np.sqrt(r2[overlap])
        penetration = 1-r/RADIUS
        # Synthetic normal penalty in N. Hardness is a dimensionless multiplier.
        force = (delta[overlap].T @ (penetration/np.maximum(r,1e-6))) * VOL*2.6*hardness
        if speed>.05:
            self.wear[sl][overlap] += (penetration+.04)*(dt*56*speed/hardness)
            gone = overlap & (self.wear[sl]>=1.)
            if gone.any():
                ix = tuple(np.nonzero(gone)[i]+lo[i] for i in range(3))
                flat = np.ravel_multi_index(ix,SHAPE)
                self.removed.extend(flat.tolist())
                self.hit += int(self.anatomy.goal[ix].sum())
                self.spill += int((~self.anatomy.allowed[ix]).sum())
                self.field[ix] = 0.
        return force
